"""Random search and grouped multivariate TPE on the Stage 3 search space, with 64-slot search records (protocol pages 8 and 9).

Arms built here (the two language-model continuations belong to llm_pipeline/stage3_search/v46/runner.py):
    random             random opening, then random search
    tpe_random_start   the same random opening, then TPE
    tpe_llm_start      the language-model opening, then TPE
    random_llm_start   the language-model opening, then random search
Every arm has its own 64-slot search record. An opening is copied slot by slot (proposals, scores, errors, repeats) into every arm
that shares it and keeps its slot numbers. Each proposal spends one slot, also a repeat, an error or a malformed proposal.
The continuation of an arm is a deterministic function of its recorded seed, its opening and the evaluator's answers, so a
stopped run is resumed by checking every copied opening outcome against its source and every continuation outcome
against the deterministic evaluator. These verification lookups do not spend additional proposal slots."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

from . import catalogue

CAP = 64                     # slots per search (page 8)
START = 8                    # finite scores that end an opening (page 8)
CHECKPOINTS = (8, 16, 32, 64)
ARMS = {"random": ("random", "random"), "tpe_random_start": ("random", "tpe"),
        "tpe_llm_start": ("llm", "tpe"), "random_llm_start": ("llm", "random")}
TPE_SETTINGS = {"multivariate": True, "group": True, "n_ei_candidates": 24, "n_startup_trials": START}     # page 8
OPTUNA_VERSION = "4.9.0"

# ordered integer encodings (page 8); every other setting is categorical
FACTOR_MEAN = ["full", "half_blend", "recent_36"]             # recent-mean weight in halves: 0, 1, 2
ENTRY = ["one_tenth", "one_fifth", "one_third"]               # cutoff rank 0, 1, 2
CATEGORICAL = ("return_scaling", "characteristics", "fit_history", "pricing_alpha", "leg_weights", "covariance_history",
               "covariance_estimator")


class OpeningError(RuntimeError):
    """An opening that does not belong to the run that tries to import it (other portfolio, repetition, evaluator or identity)."""


class OpeningUnfinished(RuntimeError):
    """An opening with fewer than eight finite scores and slots still unspent: its producer has not finished."""


def opening_state(rows, cap: int = CAP, start: int = START) -> str:
    """'complete' (eight finite scores), 'exhausted' (the cap was spent first) or 'unfinished' (neither yet)."""
    if len(rows) > cap:
        raise OpeningError(f"an opening of {len(rows)} slots exceeds the cap of {cap}")
    if finite(rows[:-1]) >= start:
        raise OpeningError(f"the opening continues after its {start}th finite score; it must end exactly there")
    if finite(rows) >= start:
        return "complete"
    return "exhausted" if len(rows) == cap else "unfinished"


def opening_digest(rows) -> str:
    """Fingerprint of an opening's content: every slot's number, proposal, score and error, in order."""
    return hashlib.sha256(json.dumps([[r["slot"], r["proposal"], r["score_millionths"], r["error"]] for r in rows], sort_keys=True).encode()).hexdigest()


def pin_opening(dest_dir, source: str, opening_id: str, rows, expected_sha256: str | None = None) -> str:
    """Bind a destination block to ONE opening per source. The first use records the opening's identity and content
    fingerprint in <dest>/openings.json; every later use (another search method, a rerun) must present the same content.
    expected_sha256 is a fingerprint pinned by the caller from elsewhere (for example the runner owner's manifest) and is
    checked first, so that the offered directory cannot vouch for itself. Raises OpeningError before anything is written."""
    digest = opening_digest(rows)
    if expected_sha256 is not None and digest != expected_sha256:
        raise OpeningError(f"the {source} opening offered has fingerprint {digest[:12]}..., the pinned one is {expected_sha256[:12]}...")
    f = Path(dest_dir) / "openings.json"
    pins = json.loads(f.read_text()) if f.exists() else {}
    entry = {"opening_id": opening_id, "sha256": digest, "slots": len(rows), "finite": finite(rows)}
    if source in pins:
        if pins[source] != entry:
            raise OpeningError(f"this block is already bound to another {source} opening ({pins[source]['sha256'][:12]}..., "
                               f"{pins[source]['slots']} slots); offered {digest[:12]}..., {len(rows)} slots")
        return digest
    pins[source] = entry
    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    _write_json(f, pins)
    return digest


def opening_identity(source: str, strategy: str, block: str, seed, evaluator_version: str) -> str:
    """The identity a destination expects of the opening it imports: who made it, for which portfolio and repetition,
    from which recorded seed (random stream seed, or the runner's order seed), scored by which evaluator version."""
    return f"{source}|{strategy}|{block}|{seed}|{evaluator_version}"


def seed_of(master_seed, strategy: str, block: str, stream: str) -> int:
    """An independent recorded seed per strategy, block and stream (page 8)."""
    h = hashlib.sha256(json.dumps([str(master_seed), strategy, block, stream]).encode()).digest()
    return int.from_bytes(h[:4], "big")


# ----------------------------------------------------------------------------- proposals

def random_proposal(strategy: str, rng: random.Random) -> dict:
    """Each active setting uniformly, with replacement; at one factor the covariance estimator is not drawn (page 8)."""
    d = catalogue.domain()
    out = {}
    for name in d.settings_of(strategy):
        if name == "covariance_estimator" and out.get("factors") == 1:
            continue
        out[name] = rng.choice(list(d.SETTINGS[name][1]))
    return out


def _categories(name):
    return list(catalogue.domain().SETTINGS[name][1])


def suggest(trial, strategy: str) -> dict:
    """Ask an Optuna trial for one proposal (define-by-run) and decode it to the vocabulary of the request component."""
    d = catalogue.domain()
    out = {}
    for name in d.settings_of(strategy):
        if name == "factors":
            out[name] = trial.suggest_int("factors", 1, 8)
        elif name == "smoothing":
            out[name] = round(trial.suggest_int("smoothing", 0, 9) / 10, 1)
        elif name == "retention_buffer":
            out[name] = trial.suggest_int("retention_buffer", 0, 10, step=5)
        elif name == "factor_mean":
            out[name] = FACTOR_MEAN[trial.suggest_int("factor_mean", 0, 2)]
        elif name == "entry_fraction":
            out[name] = ENTRY[trial.suggest_int("entry_fraction", 0, 2)]
        elif name == "covariance_estimator" and out["factors"] == 1:
            continue
        else:
            out[name] = trial.suggest_categorical(name, _categories(name))
    return out


def encode(strategy: str, config: dict):
    """(params, distributions) of a canonical configuration, in the same encoding as suggest."""
    from optuna.distributions import CategoricalDistribution, IntDistribution
    d = catalogue.domain()
    params, dist = {}, {}
    for name in d.settings_of(strategy):
        v = config[name]
        if name == "factors":
            params[name], dist[name] = int(v), IntDistribution(1, 8)
        elif name == "smoothing":
            params[name], dist[name] = int(round(v * 10)), IntDistribution(0, 9)
        elif name == "retention_buffer":
            params[name], dist[name] = int(v), IntDistribution(0, 10, step=5)
        elif name == "factor_mean":
            params[name], dist[name] = FACTOR_MEAN.index(v), IntDistribution(0, 2)
        elif name == "entry_fraction":
            params[name], dist[name] = ENTRY.index(v), IntDistribution(0, 2)
        elif name == "covariance_estimator" and config["factors"] == 1:
            continue
        else:
            params[name], dist[name] = v, CategoricalDistribution(_categories(name))
    return params, dist


def grade(strategy: str, proposal, evaluate):
    """(canonical configuration or None, score in millionths or None, error or None) for one raw proposal."""
    config, err = catalogue.domain().read_proposal(strategy, proposal)
    if config is None:
        return None, None, "INVALID_CONFIGURATION"
    score, err = evaluate(strategy, config)
    if (score is None) == (err is None) or (score is not None and type(score) is not int):
        raise RuntimeError(f"the evaluator returned {score!r}, {err!r}: exactly one integer score or one error code is required")
    return config, score, err


# ----------------------------------------------------------------------------- openings

def finite(rows) -> int:
    return sum(r["score_millionths"] is not None for r in rows)


def random_opening(strategy: str, evaluate, seed: int, cap: int = CAP, start: int = START, stored=None, path=None, block: str = "") -> list:
    """Eight random proposals, then exactly the shortfall of finite scores again from the same stream, until eight finite
    scores exist or the cap is reached (page 9). With `path`, every slot is appended to that file as soon as it is scored,
    under a header that names the portfolio, repetition, seed, evaluator and cap; a later call checks the header against
    the run that resumes it and verifies each stored draw and evaluator outcome before continuing."""
    version = getattr(evaluate, "version", "unnamed")
    header = {"type": "header", "source": "random", "strategy": strategy, "block": block, "seed": seed, "cap": cap, "start": start,
              "evaluator": version, "opening_id": opening_identity("random", strategy, block, seed, version)}
    stored = list(stored or [])
    persisted = 0
    if path is not None:
        path = Path(path)
        if path.exists():
            lines = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            if not lines or lines[0] != header:
                found = {k: lines[0].get(k) for k in ("strategy", "block", "seed", "evaluator", "cap")} if lines else None
                raise OpeningError(f"{path} belongs to another run ({found}); expected "
                                   f"{ {k: header[k] for k in ('strategy', 'block', 'seed', 'evaluator', 'cap')} }")
            if stored and not _same_record(stored, lines[1:]):
                raise OpeningError(f"resume: supplied opening differs from {path}")
            stored = lines[1:]
            persisted = len(stored)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            _append(path, header)
    rng = random.Random(seed)
    rows = []
    while finite(rows) < start and len(rows) < cap:
        want = min(start - finite(rows), cap - len(rows))
        batch = [random_proposal(strategy, rng) for _ in range(want)]      # the batch is committed before any of its scores
        for proposal in batch:
            slot = len(rows) + 1
            if stored:
                row = stored.pop(0)
                config, score, error = grade(strategy, proposal, evaluate)
                expected = {"slot": slot, "proposal": proposal, "config": config, "score_millionths": score, "error": error}
                if not _same_record(row, expected):
                    raise OpeningError(f"resume: stored opening slot {slot} no longer matches its draw or evaluator result")
            else:
                config, score, err = grade(strategy, proposal, evaluate)
                row = {"slot": slot, "proposal": proposal, "config": config, "score_millionths": score, "error": err}
            if path is not None and slot > persisted:
                _append(path, row)
            rows.append(row)
    if stored:
        raise OpeningError("resume: the stored opening holds more slots than the replayed stream produces")
    return rows


def llm_opening(block_dir, strategy: str, block: str | None = None, evaluate=None, order_seed=None, verify_scores: bool = True) -> list:
    """The opening recorded by the v46 runner in <block_dir>/events.jsonl (observations owned by 'opening'), in slot order.
    When the destination names its repetition and evaluator, the runner's own meta.json (the trusted run record) must agree
    on portfolio, repetition, evaluator version and, if given, order seed; every recorded outcome must be consistent with
    the proposal it belongs to, and (verify_scores) equal to what the destination's evaluator returns for it. A mismatch
    raises OpeningError before anything is written to a destination search record."""
    block_dir = Path(block_dir)
    if block is not None or evaluate is not None:
        meta_file = block_dir / "meta.json"
        if not meta_file.exists():
            raise OpeningError(f"{block_dir} has no meta.json: the origin of this opening cannot be checked")
        meta = json.loads(meta_file.read_text())
        want = {"strategy": strategy}
        if block is not None:
            want["block"] = block
        if evaluate is not None:
            want["evaluator"] = getattr(evaluate, "version", "unnamed")
        if order_seed is not None:
            want["order_seed"] = order_seed
        bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
        if bad:
            raise OpeningError(f"the opening in {block_dir} belongs to another run: " +
                               "; ".join(f"{k} is {a!r}, expected {b!r}" for k, (a, b) in bad.items()))
    rows = []
    for line in (block_dir / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("type") == "observation" and e.get("owner") == "opening":
            config, _ = catalogue.domain().read_proposal(strategy, e["proposal"])
            rows.append({"slot": e["slot"], "proposal": e["proposal"], "config": config,
                         "score_millionths": e.get("score_millionths"), "error": e.get("error")})
    rows.sort(key=lambda r: r["slot"])
    if [r["slot"] for r in rows] != list(range(1, len(rows) + 1)):
        raise OpeningError("the recorded opening does not have contiguous slots from 1")
    for r in rows:
        score, err = r["score_millionths"], r["error"]
        if (score is None) == (err is None) or (r["config"] is None) != (err == "INVALID_CONFIGURATION") \
                or (score is not None and type(score) is not int):
            raise OpeningError(f"opening slot {r['slot']}: the recorded outcome does not fit a {strategy} proposal")
        if verify_scores and evaluate is not None and r["config"] is not None and evaluate(strategy, r["config"]) != (score, err):
            raise OpeningError(f"opening slot {r['slot']}: the recorded result differs from this evaluator's result")
    return rows


# ----------------------------------------------------------------------------- one arm

def sampler_defaults() -> dict:
    """Every constructor default of Optuna's TPE sampler that can be written down, so that the search record's header freezes the
    remaining defaults as well as the four settings the protocol names (page 8)."""
    import inspect
    import optuna
    out = {}
    for name, p in inspect.signature(optuna.samplers.TPESampler.__init__).parameters.items():
        if name not in ("self", "seed") and (p.default is None or isinstance(p.default, (bool, int, float, str))):
            out[name] = p.default
    return out


def _sampler(seed: int, **overrides):
    import optuna
    if optuna.__version__ != OPTUNA_VERSION:
        raise RuntimeError(f"Optuna {optuna.__version__} found; the protocol fixes {OPTUNA_VERSION}")
    settings = dict(TPE_SETTINGS, **overrides)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optuna.samplers.TPESampler(seed=seed, **settings)


def run_arm(arm: str, strategy: str, block: str, opening: list, evaluate, seed: int, ledger_path, cap: int = CAP,
            start: int = START, tpe_overrides: dict | None = None, opening_id: str | None = None) -> list:
    """Run or resume one arm to slot `cap`. Returns the search record's rows (one per slot). An unfinished opening raises
    OpeningUnfinished before anything is written; an opening that spent the cap is copied, flagged, and the arm stops."""
    source, method = ARMS[arm]
    state = opening_state(opening, cap, start)
    if state == "unfinished":
        raise OpeningUnfinished(f"{strategy}/{block}/{arm}: the opening has {len(opening)} slots and {finite(opening)} finite scores "
                                f"under a cap of {cap}; its producer has not finished")
    ledger_path = Path(ledger_path); ledger_path.parent.mkdir(parents=True, exist_ok=True)
    header = {"type": "header", "arm": arm, "strategy": strategy, "block": block, "opening_source": source, "method": method,
              "seed": seed, "cap": cap, "start": start, "evaluator": getattr(evaluate, "version", "unnamed"), "opening_id": opening_id,
              "opening_sha256": opening_digest(opening),
              "tpe": dict(sampler_defaults(), **TPE_SETTINGS, **(tpe_overrides or {}), optuna=OPTUNA_VERSION) if method == "tpe" else None}
    stored = []
    if ledger_path.exists():
        lines = [json.loads(l) for l in ledger_path.read_text().splitlines() if l.strip()]
        if not lines or lines[0] != header:
            raise RuntimeError(f"{ledger_path} was written under other settings; an arm is resumed only under the same")
        tail = lines[1:]
        flag = {"type": "flag", "what": f"opening exhausted at the cap of {cap} slots with {finite(opening)} finite scores; the arm stops"}
        if state == "exhausted" and tail and tail[-1] == flag:
            tail = tail[:-1]
        if len(tail) > cap or any(row.get("type") != "slot" for row in tail):
            raise RuntimeError(f"resume: invalid or excess trial records in {ledger_path}")
        stored = tail
    else:
        _append(ledger_path, header)
    rows = []

    def enter(row):
        k = len(rows)
        if k < len(stored):
            if not _same_record(stored[k], row):
                raise RuntimeError(f"resume: replayed slot {row['slot']} of {arm} differs from the stored ledger")
        else:
            _append(ledger_path, row)
        rows.append(row)
        return row

    for r in opening:                                                       # the opening keeps its slot numbers
        enter({"type": "slot", "slot": r["slot"], "phase": "opening", "proposal": r["proposal"], "config": r["config"],
               "score_millionths": r["score_millionths"], "error": r["error"]})
    if state == "exhausted":                                                # the cap was spent first: keep, flag, stop
        if not any(l.get("type") == "flag" for l in (json.loads(x) for x in ledger_path.read_text().splitlines())):
            _append(ledger_path, {"type": "flag", "what": f"opening exhausted at the cap of {cap} slots with {finite(opening)} finite scores; the arm stops"})
        return rows

    if method == "random":
        rng = random.Random(seed)
        while len(rows) < cap:
            proposal = random_proposal(strategy, rng)
            config, score, err = grade(strategy, proposal, evaluate)
            enter({"type": "slot", "slot": len(rows) + 1, "phase": "continuation", "proposal": proposal, "config": config,
                   "score_millionths": score, "error": err})
        return rows

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study = optuna.create_study(direction="maximize", sampler=_sampler(seed, **(tpe_overrides or {})))
        for r in opening:                                                   # malformed proposals have no Optuna trial
            if r["config"] is None:
                continue
            params, dist = encode(strategy, r["config"])
            if r["score_millionths"] is not None:
                study.add_trial(optuna.trial.create_trial(params=params, distributions=dist, value=float(r["score_millionths"])))
            else:
                study.add_trial(optuna.trial.create_trial(params=params, distributions=dist, state=optuna.trial.TrialState.FAIL))
        while len(rows) < cap:
            trial = study.ask()
            proposal = suggest(trial, strategy)
            config, score, err = grade(strategy, proposal, evaluate)
            if score is not None:
                study.tell(trial, float(score))                             # COMPLETE, also for a repeated configuration
            else:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            enter({"type": "slot", "slot": len(rows) + 1, "phase": "continuation", "proposal": proposal, "config": config,
                   "score_millionths": score, "error": err, "trial": trial.number,
                   "trial_state": "COMPLETE" if score is not None else "FAIL"})
    return rows


def _same_record(first, second):
    # Python equates True, 1 and 1.0. Trial records distinguish JSON booleans, integers and floats.
    return json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(second, sort_keys=True, allow_nan=False)


@contextmanager
def _block_lock(directory):
    # Separate submissions can update different arms of the same block concurrently.
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _write_json(path, record):
    """Replace a snapshot only after its complete new contents have reached disk."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(record, out, indent=1, sort_keys=True)
            out.flush()
            os.fsync(out.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _append(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, sort_keys=True) + "\n"); f.flush(); os.fsync(f.fileno())


# ----------------------------------------------------------------------------- summaries

def incumbents(rows, checkpoints=CHECKPOINTS) -> dict:
    """Best six-decimal score by each checkpoint; the first proposal that attains a tied best keeps it (page 9).
    A checkpoint beyond the last slot spent is marked {"reached": False}; None means reached with no finite score."""
    out = {}
    spent = max((r["slot"] for r in rows), default=0)
    for cp in checkpoints:
        if cp > spent:
            out[cp] = {"reached": False}
            continue
        best = None
        for r in rows:
            if r["slot"] <= cp and r["score_millionths"] is not None and (best is None or r["score_millionths"] > best["score_millionths"]):
                best = r
        out[cp] = None if best is None else {"score_millionths": best["score_millionths"], "slot": best["slot"], "config": best["config"]}
    return out


def summary(rows, checkpoints=CHECKPOINTS) -> dict:
    """Counts only at each checkpoint (slots, finite, distinct valid settings, repeats) with the incumbent; the slot at which
    the opening ended, its finite and distinct counts and best score, and the gain after it. A negative finite score counts
    as a success."""
    def counts(sub):
        keys = [json.dumps(r["config"], sort_keys=True) for r in sub if r["config"] is not None]
        return {"slots": len(sub), "finite": finite(sub), "errors": sum(r["error"] is not None for r in sub),
                "invalid": sum(r["config"] is None for r in sub), "distinct_valid_settings": len(set(keys)), "repeats": len(keys) - len(set(keys))}
    out = counts(rows)
    inc = incumbents(rows, checkpoints)
    out["incumbents"] = inc
    out["checkpoints"] = {cp: {"reached": False} if inc[cp] == {"reached": False} else
                          dict(counts([r for r in rows if r["slot"] <= cp]), reached=True,
                               incumbent_millionths=None if inc[cp] is None else inc[cp]["score_millionths"])
                          for cp in checkpoints}
    op = [r for r in rows if r.get("phase") == "opening"]
    best = lambda sub: max((r["score_millionths"] for r in sub if r["score_millionths"] is not None), default=None)
    b_open, b_all = best(op), best(rows)
    out["opening"] = dict(counts(op), end_slot=len(op), best_millionths=b_open,
                          gain_after_opening_millionths=None if b_open is None or b_all is None else b_all - b_open)
    return out


def llm_rows(block_dir, strategy: str, arm: str) -> list:
    """The slots of one language-model route ('shown' = scored, 'withheld') as the runner recorded them: its opening, then
    its own continuation, in the row layout of the classical search records."""
    rows = []
    for line in (Path(block_dir) / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("type") == "observation" and e.get("owner") in ("opening", arm):
            config, _ = catalogue.domain().read_proposal(strategy, e["proposal"])
            rows.append({"slot": e["slot"], "phase": "opening" if e["owner"] == "opening" else "continuation", "proposal": e["proposal"],
                         "config": config, "score_millionths": e.get("score_millionths"), "error": e.get("error")})
    rows.sort(key=lambda r: r["slot"])
    if [r["slot"] for r in rows] != list(range(1, len(rows) + 1)):
        raise RuntimeError(f"the recorded {arm} route does not have contiguous slots from 1")
    return rows


def llm_summary(block_dir, strategy: str) -> dict:
    """The two language-model routes summarised by the same function, and so in the same layout, as the classical ones."""
    return {f"llm_{arm}": summary(llm_rows(block_dir, strategy, arm)) for arm in ("shown", "withheld")}


def run_block(strategy: str, block: str, evaluate, master_seed, out_dir, llm_block_dir=None, arms=None, cap: int = CAP,
              llm_order_seed=None, expected_llm_opening_sha256: str | None = None) -> dict:
    """All classical arms of one block. The random opening feeds 'random' and 'tpe_random_start'; when the runner's block
    directory is given, its opening feeds 'tpe_llm_start' and 'random_llm_start'. Seeds are recorded in every search record's header."""
    out_dir = Path(out_dir) / strategy / block
    arms = list(arms or (list(ARMS) if llm_block_dir else ["random", "tpe_random_start"]))
    openings, result = {}, {}
    version = getattr(evaluate, "version", "unnamed")
    ids = {}
    # 1. everything that can refuse the block is checked before anything is written to the destination
    if any(ARMS[a][0] == "llm" for a in arms) and llm_block_dir is None:
        raise ValueError("the language-model opening needs the runner's block directory")
    # A summary copied alongside a random-only search imports the very same Claude opening.
    if llm_block_dir is not None:
        openings["llm"] = llm_opening(llm_block_dir, strategy, block=block, evaluate=evaluate, order_seed=llm_order_seed)
        if opening_state(openings["llm"], cap) == "unfinished":
            raise OpeningUnfinished(f"{strategy}/{block}: the language-model opening has {len(openings['llm'])} slots and "
                                    f"{finite(openings['llm'])} finite scores; its producer has not finished")
        meta = json.loads((Path(llm_block_dir) / "meta.json").read_text())
        ids["llm"] = opening_identity("llm", strategy, block, meta.get("order_seed"), version)
        pins = json.loads((out_dir / "openings.json").read_text()) if (out_dir / "openings.json").exists() else {}
        digest = opening_digest(openings["llm"])
        if expected_llm_opening_sha256 is not None and digest != expected_llm_opening_sha256:
            raise OpeningError(f"the language-model opening offered has fingerprint {digest[:12]}..., the pinned one is {expected_llm_opening_sha256[:12]}...")
        if "llm" in pins and pins["llm"]["sha256"] != digest:
            raise OpeningError(f"this block is already bound to another llm opening ({pins['llm']['sha256'][:12]}...); offered {digest[:12]}...")
    seeds = {"master_seed": str(master_seed), "strategy": strategy, "block": block, "bits": 32,
             "rule": "first 4 bytes of sha256(json([master_seed, strategy, block, stream]))",
             "streams": {s: seed_of(master_seed, strategy, block, s) for s in ["random_opening"] + list(ARMS)}}
    seed_file = out_dir / "seeds.json"                                      # the recorded random streams of this block (page 8)
    with _block_lock(out_dir):
        if seed_file.exists() and json.loads(seed_file.read_text()) != seeds:
            raise RuntimeError(f"{seed_file} was written under another master seed; a block is resumed only under the same")
        sf = out_dir / "summary.json"
        merged = json.loads(sf.read_text()) if sf.exists() else {}
        if llm_block_dir is not None:
            for arm in ("shown", "withheld"):
                rows = llm_rows(llm_block_dir, strategy, arm)
                prefix = [row for row in rows if row["phase"] == "opening"]
                if opening_digest(prefix) != opening_digest(openings["llm"]) or rows[:len(prefix)] != prefix:
                    raise OpeningError("summary does not start with the authenticated opening")
                if len(rows) > CAP:
                    raise OpeningError(f"summary exceeds the {CAP}-trial budget")
                for row in rows[len(prefix):]:
                    config, score, error = grade(strategy, row["proposal"], evaluate)
                    if not _same_record([row["config"], row["score_millionths"], row["error"]], [config, score, error]):
                        raise OpeningError(f"{arm} trial {row['slot']}: recorded outcome differs from this evaluator")
                name = f"llm_{arm}"
                if name in merged:
                    n = merged[name]["slots"]
                    if len(rows) < n:
                        raise OpeningError(f"{name}: stale summary has {len(rows)} trials; the destination already has {n}")
                    previous = json.loads(json.dumps(summary(rows[:n])))
                    if not _same_record(merged[name], previous):
                        raise OpeningError(f"{name}: incoming history disagrees with the previous summary")
                result[name] = summary(rows)
        if not seed_file.exists():
            _write_json(seed_file, seeds)
        if "llm" in openings:
            pin_opening(out_dir, "llm", ids["llm"], openings["llm"], expected_llm_opening_sha256)
        if any(ARMS[a][0] == "random" for a in arms):
            seed = seed_of(master_seed, strategy, block, "random_opening")
            openings["random"] = random_opening(strategy, evaluate, seed, cap=cap, path=out_dir / "random_opening.jsonl", block=block)
            ids["random"] = opening_identity("random", strategy, block, seed, version)
            pin_opening(out_dir, "random", ids["random"], openings["random"])
        for arm in arms:
            rows = run_arm(arm, strategy, block, openings[ARMS[arm][0]], evaluate, seed_of(master_seed, strategy, block, arm),
                           out_dir / f"{arm}.jsonl", cap=cap, opening_id=ids[ARMS[arm][0]])
            result[arm] = summary(rows)
        merged.update(json.loads(json.dumps(result)))
        _write_json(sf, merged)
        return result
