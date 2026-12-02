"""Freeze search winners without loading any later-period observations."""
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from llm_pipeline.stage3_search.evaluator import catalogue, search
from llm_pipeline.stage3_search.evaluator.validate_reference import ref_config

STRATEGIES = ("spread", "tangency")
CHECKPOINTS = tuple(search.CHECKPOINTS)
PERIODS = {"search": ["2007-08", "2013-11"], "bridge": "2013-12",
           "later": ["2014-01", "2020-08"], "final_book": "2020-09"}
REFERENCE_ARMS = ("reference_unsmoothed", "reference_smoothing_only")
SCHEMA = "stage3-heldout-selection/v1"
FINANCIAL_ERRORS = {"FIT_FAILED", "PORTFOLIO_FAILED", "UNDEFINED_SCORE"}


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _safe_filename(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) is not None


def _validate_plan(plan):
    _check(isinstance(plan, dict) and set(plan) == {"arms", "blocks"}, "plan must declare arms and blocks")
    arms, blocks = plan["arms"], plan["blocks"]
    _check(isinstance(arms, list) and arms and all(_safe_filename(a) for a in arms)
           and len(arms) == len(set(arms)) and not set(arms).intersection(REFERENCE_ARMS),
           "expected distinct named search arms")
    _check(isinstance(blocks, list) and blocks, "expected one or more blocks")
    ids, reps = set(), set()
    for b in blocks:
        _check(isinstance(b, dict) and {"block", "replicate", "directory"} <= set(b)
               <= {"block", "replicate", "directory", "freeze_file"}, "invalid planned block")
        _check(_safe_filename(b["block"]) and b["block"] not in ids and type(b["replicate"]) is int
               and b["replicate"] > 0 and b["replicate"] not in reps, "duplicate or invalid replicate/block")
        folder = Path(b["directory"])
        _check(not folder.is_absolute() and ".." not in folder.parts, "use a relative archive directory")
        if "freeze_file" in b:
            _check(_safe_filename(b["freeze_file"]), "invalid freeze file name")
        ids.add(b["block"])
        reps.add(b["replicate"])


def _same_fields(actual, expected, label):
    for k, v in expected.items():
        _check(k in actual and encoded(actual[k]) == encoded(v), f"{label}: wrong {k}")


def build_lock(project_root, plan, evaluator):
    """Derive every selection from the declared complete search archives and a read-only evaluator.

    A block directory contains a repetition freeze, two portfolio manifests, each
    shared opening, the final arm search records and their independently stored result
    summaries. No later results or global catalogue maximizers enter selection.
    """
    _validate_plan(plan)
    _check(getattr(evaluator, "read_only", None) is True and bool(evaluator.version),
           "a versioned, read-only search evaluator is required")
    root = Path(project_root).resolve()
    sources, cache, selections, references = {}, {}, [], []
    domain = catalogue.domain()

    def read_source(path):
        path = path.resolve()
        name = str(path.relative_to(root))
        data = path.read_bytes()
        sources[name] = digest(data)
        return json.loads(data), sources[name]

    def score(strategy, config):
        key = (strategy, catalogue.key(strategy, config))
        if key not in cache:
            value, error = evaluator(strategy, config)
            _check((type(value) is int and error is None) or
                   (value is None and error in FINANCIAL_ERRORS), "invalid search evaluator outcome")
            cache[key] = value, error
        return cache[key]

    def validate_rows(rows, strategy, opening_length, expected_length):
        _check(isinstance(rows, list) and len(rows) == expected_length, "unexpected number of charged search trials")
        for i, row in enumerate(rows, 1):
            _check(type(row.get("slot")) is int and row["slot"] == i, "missing, repeated or unordered trial number")
            _check(row["phase"] == ("opening" if i <= opening_length else "continuation"), "incorrect trial phase")
            canonical, error = domain.read_proposal(strategy, row["proposal"])
            _check(encoded(row["config"]) == encoded(canonical), "saved configuration differs from submitted proposal")
            expected = (None, error) if canonical is None else score(strategy, canonical)
            _check(encoded([row["score_millionths"], row["error"]]) == encoded(list(expected)),
                   "saved outcome differs from read-only search table")

    for block in plan["blocks"]:
        folder = root / block["directory"]
        rep, name = block["replicate"], block["block"]
        freeze, _ = read_source(folder / block.get("freeze_file", f"repetition_{rep:02d}_freeze.json"))
        _same_fields(freeze, {"table_version": evaluator.version, "block_id": name, "repetition": rep,
                              "trial_budget_per_arm": search.CAP, "finite_opening_trials": search.START,
                              "later_period": "sealed"}, "repetition freeze")
        _check(sorted(freeze["strategies"]) == sorted(STRATEGIES), "incomplete portfolio scope")
        for strategy in STRATEGIES:
            run = folder / strategy
            manifest, stamp = read_source(run / "manifest.json")
            _check(stamp == freeze["portfolio_manifest_sha256"][strategy], "portfolio manifest fingerprint mismatch")
            identity = {"repetition": rep, "excluded_from_production": False, "purpose": freeze["protocol_role"]}
            _same_fields(manifest, {**identity, "strategy": strategy, "block": name, "evaluator": evaluator.version,
                                    "cap": search.CAP, "opening_successes": search.START, "seed": freeze["master_seed"]},
                         "portfolio manifest")
            opening, _ = read_source(run / "opening.json")
            prefix = opening["rows"]
            validate_rows(prefix, strategy, len(prefix), len(prefix))
            _check(search.opening_state(prefix) != "unfinished" and search.opening_digest(prefix) == opening["digest"],
                   "incomplete opening or opening fingerprint mismatch")
            result, _ = read_source(run / "result.json")
            _same_fields(result, {**identity, "opening_digest": opening["digest"], "opening_trials": len(prefix),
                                  "opening_finite": search.finite(prefix)}, "completed run")
            _check(set(result["arms"]) == set(plan["arms"]), "archive arm set differs from declared scope")
            for arm in plan["arms"]:
                ledger, _ = read_source(run / f"{arm}.json")
                rows = ledger["rows"]
                validate_rows(rows, strategy, len(prefix), search.CAP)
                _check(ledger["opening_digest"] == opening["digest"]
                       and search.opening_digest(rows[:len(prefix)]) == opening["digest"], "wrong shared opening")
                summary = search.summary(rows)
                _check(json.loads(json.dumps(summary)) == result["arms"][arm], "completed arm summary disagrees with ledger")
                for checkpoint in CHECKPOINTS:
                    winner = summary["incumbents"][checkpoint]
                    selections.append(dict(strategy=strategy, replicate=rep, block=name, arm=arm,
                                           checkpoint=checkpoint, winner_trial=winner["slot"] if winner else None,
                                           config=winner["config"] if winner else None,
                                           score_millionths=winner["score_millionths"] if winner else None))

    for strategy in STRATEGIES:
        opts = []
        for i in range(10):
            config = ref_config(strategy, 5, i / 10)
            value, error = score(strategy, config)
            opts.append(dict(strategy=strategy, config=config, score_millionths=value, error=error))
        finite = [o for o in opts if o["error"] is None]
        _check(finite, f"{strategy}: no finite smoothing-only reference")
        # Ascending gamma means max retains the lowest smoothing on a score tie.
        best = max(finite, key=lambda o: o["score_millionths"])
        for arm, option in zip(REFERENCE_ARMS, (opts[0], best)):
            references.append(dict(arm=arm, **option))
    from .study import reporting_contract

    return {"schema": SCHEMA, "periods": dict(PERIODS), "plan": plan, "evaluator_version": evaluator.version,
            "reporting_contract": reporting_contract(),
            "checkpoints": list(CHECKPOINTS), "source_sha256": sources, "selections": selections, "references": references}


def _validate_lock(lock):
    from .study import reporting_contract

    _check(isinstance(lock, dict) and lock.get("reporting_contract") == reporting_contract(),
           "reporting code, environment or statistical contract differs from selection lock")
    _check(isinstance(lock, dict) and lock.get("schema") == SCHEMA and lock.get("periods") == PERIODS
           and lock.get("checkpoints") == list(CHECKPOINTS), "invalid selection lock schema, dates or checkpoints")
    _validate_plan(lock["plan"])
    _check(isinstance(lock.get("evaluator_version"), str) and bool(lock["evaluator_version"])
           and lock.get("source_sha256") and all(re.fullmatch(r"[0-9a-f]{64}", v) for v in lock["source_sha256"].values()),
           "missing or invalid lock provenance")
    want = [(s, b["replicate"], b["block"], a, cp) for b in lock["plan"]["blocks"]
            for s in STRATEGIES for a in lock["plan"]["arms"] for cp in CHECKPOINTS]
    got = []
    for r in lock["selections"]:
        got.append(tuple(r[k] for k in ("strategy", "replicate", "block", "arm", "checkpoint")))
        if r["config"] is None:
            _check(r["score_millionths"] is None and r["winner_trial"] is None, "inconsistent missing incumbent")
        else:
            _check(encoded(catalogue.canonical(r["strategy"], r["config"])) == encoded(r["config"])
                   and type(r["winner_trial"]) is int and 1 <= r["winner_trial"] <= r["checkpoint"]
                   and type(r["score_millionths"]) is int, "invalid checkpoint winner")
    _check(got == want, "incomplete, duplicate or misplaced selection")
    _check([(r["strategy"], r["arm"]) for r in lock["references"]] ==
           [(s, a) for s in STRATEGIES for a in REFERENCE_ARMS], "incomplete reference set")
    for r in lock["references"]:
        smoothing = r["config"]["smoothing"]
        _check(r["config"] == ref_config(r["strategy"], 5, smoothing) and
               (r["arm"] != REFERENCE_ARMS[0] or smoothing == 0.0), "invalid reference configuration")
        catalogue.canonical(r["strategy"], r["config"])
        _check((type(r["score_millionths"]) is int and r["error"] is None)
               or (r["arm"] == REFERENCE_ARMS[0] and r["score_millionths"] is None and r["error"] in FINANCIAL_ERRORS),
               "invalid reference outcome")


def write_lock(path, lock):
    """Create atomically without replacement. An identical retry is idempotent."""
    _validate_lock(lock)
    path = Path(path)
    data = encoded(lock)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            try:
                os.link(tmp_path, path)
                directory = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise FileExistsError(f"a different selection lock already exists at {path}") from None
        finally:
            tmp_path.unlink(missing_ok=True)
    return digest(data)


def read_lock(path, expected_sha256):
    """Require an independently retained digest before opening later data."""
    data = Path(path).read_bytes()
    _check(digest(data) == expected_sha256, "selection lock SHA-256 mismatch")
    lock = json.loads(data)
    _validate_lock(lock)
    return lock
