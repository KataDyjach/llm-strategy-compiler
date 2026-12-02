"""Synthetic search records only. Each test constructs a fresh complete paired archive."""
import copy
import hashlib
import json

import pytest

from llm_pipeline.stage3_search.evaluator import catalogue, search
from llm_pipeline.stage3_search.evaluator.validate_reference import ref_config

from . import selection as S


class SyntheticSearch:
    read_only = True
    version = "synthetic-search-v1"

    def __call__(self, strategy, config):
        if config["factors"] == 8:
            return None, "FIT_FAILED"
        # The five-factor smoothing search has a tie between 0.2 and 0.3.
        gamma = round(10 * config["smoothing"])
        distance = min(abs(gamma - 2), abs(gamma - 3))
        return 100 * config["factors"] - distance, None


def put(path, doc):
    raw = S.encoded(doc)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def make_synthetic_archive(tmp_path, replicate=1, evaluator=None):
    if evaluator is None:
        evaluator = SyntheticSearch()
    block = f"fixture_{replicate:02d}"
    folder = tmp_path / block
    folder.mkdir()
    arms = ["scalar", "financial", "random_llm_start", "tpe_llm_start"]
    plan = {"arms": arms, "blocks": [{"replicate": replicate, "block": block, "directory": block}]}
    hashes = {}
    for strategy in S.STRATEGIES:
        run = folder / strategy
        run.mkdir()
        ident = {"repetition": replicate, "purpose": "synthetic", "excluded_from_production": False}
        hashes[strategy] = put(run / "manifest.json", dict(strategy=strategy, block=block, evaluator=evaluator.version,
                               cap=64, opening_successes=8, seed=6, **ident))
        rows = []
        for slot in range(1, 65):
            c = ref_config(strategy, 2 if slot <= 16 else 3, 0.2)
            if slot == 1:
                c = None
            if slot == 2:
                c["factors"] = 8
            if slot == 3 and strategy == "tangency":
                c.update(factors=1, covariance_estimator="ledoit_wolf")
            canonical = catalogue.canonical(strategy, c) if c else None
            val, err = evaluator(strategy, canonical) if canonical else (None, "INVALID_CONFIGURATION")
            rows.append(dict(slot=slot, phase="opening" if slot <= 10 else "continuation",
                             proposal=c, config=canonical, score_millionths=val, error=err))
        end = next((i for i in range(1, len(rows) + 1) if search.finite(rows[:i]) == search.START), len(rows))
        for row in rows:
            row["phase"] = "opening" if row["slot"] <= end else "continuation"
        op = rows[:end]
        sig = search.opening_digest(op)
        put(run / "opening.json", {"digest": sig, "rows": op})
        summaries = {}
        for arm in arms:
            trajectory = copy.deepcopy(rows)
            if arm.startswith(("tpe", "random")):
                for row in trajectory[max(32, end):]:
                    row["config"]["factors"] = row["proposal"]["factors"] = 4 if arm.startswith("random") else 6
                    row["score_millionths"], row["error"] = evaluator(strategy, row["config"])
            put(run / f"{arm}.json", {"opening_digest": sig, "rows": trajectory})
            summaries[arm] = search.summary(trajectory)
        put(run / "result.json", dict(opening_trials=end, opening_finite=search.finite(op), opening_digest=sig, arms=summaries, **ident))
    put(folder / f"repetition_{replicate:02d}_freeze.json", dict(table_version=evaluator.version, block_id=block,
        repetition=replicate, trial_budget_per_arm=64, finite_opening_trials=8, later_period="sealed",
        strategies=list(S.STRATEGIES), protocol_role="synthetic", master_seed=6, portfolio_manifest_sha256=hashes))
    return plan, evaluator


def test_lock_canonical_ties_duplicates_refs_and_digest(tmp_path):
    plan, scorer = make_synthetic_archive(tmp_path)
    lock = S.build_lock(tmp_path, plan, scorer)
    assert len(lock["selections"]) == 2 * 4 * 4
    assert len(lock["references"]) == 4
    primary = [r for r in lock["selections"] if r["checkpoint"] == 64]
    assert len({(r["strategy"], catalogue.key(r["strategy"], r["config"])) for r in primary}) == 6
    assert {r["winner_trial"] for r in primary if r["arm"] in ("scalar", "financial")} == {17}
    assert [r["config"]["smoothing"] for r in lock["references"]] == [0, 0.2, 0, 0.2]
    path = tmp_path / "locked.json"
    stamp = S.write_lock(path, lock)
    assert S.write_lock(path, lock) == stamp and S.read_lock(path, stamp) == lock
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        S.read_lock(path, stamp)
    with pytest.raises(FileExistsError):
        S.write_lock(path, lock)


@pytest.mark.parametrize("fault", ["omit-arm", "wrong-score", "wrong-phase", "slot-gap", "swap-summary", "manifest", "long-opening"])
def test_reject_faulty_archive_before_lock(tmp_path, fault):
    plan, scorer = make_synthetic_archive(tmp_path)
    run = tmp_path / "fixture_01/spread"
    if fault == "omit-arm":
        plan["arms"].pop()
    elif fault == "manifest":
        p = run / "manifest.json"
        doc = json.loads(p.read_text())
        doc["strategy"] = "tangency"
        put(p, doc)
    elif fault == "long-opening":
        p = run / "opening.json"
        doc = json.loads(p.read_text())
        extra = dict(doc["rows"][-1], slot=len(doc["rows"]) + 1)
        doc["rows"].append(extra)
        doc["digest"] = search.opening_digest(doc["rows"])
        put(p, doc)
    elif fault == "swap-summary":
        p = run / "result.json"
        doc = json.loads(p.read_text())
        doc["arms"]["scalar"] = doc["arms"]["tpe_llm_start"]
        put(p, doc)
    else:
        p = run / "scalar.json"
        doc = json.loads(p.read_text())
        if fault == "wrong-score":
            doc["rows"][12]["score_millionths"] += 9
        elif fault == "wrong-phase":
            doc["rows"][12]["phase"] = "opening"
        else:
            doc["rows"][13]["slot"] = 12
        put(p, doc)
    with pytest.raises((ValueError, search.OpeningError)):
        S.build_lock(tmp_path, plan, scorer)


def test_multiple_blocks_and_exhausted_opening(tmp_path):
    plan, scorer = make_synthetic_archive(tmp_path)
    other, _ = make_synthetic_archive(tmp_path, replicate=2)
    plan["blocks"] += other["blocks"]
    run = tmp_path / "fixture_02/tangency"
    rows = [{"slot":i, "phase":"opening", "proposal":None, "config":None, "score_millionths":None,
             "error":"INVALID_CONFIGURATION"} for i in range(1, 65)]
    sig = search.opening_digest(rows)
    put(run / "opening.json", {"rows":rows, "digest":sig})
    result = json.loads((run / "result.json").read_text())
    result.update(opening_finite=0, opening_trials=64, opening_digest=sig)
    for arm in plan["arms"]:
        put(run / f"{arm}.json", {"rows":rows, "opening_digest":sig})
        result["arms"][arm] = search.summary(rows)
    put(run / "result.json", result)
    lock = S.build_lock(tmp_path, plan, scorer)
    assert len(lock["selections"]) == 64
    assert all(v["config"] is None for v in lock["selections"] if v["replicate"] == 2 and v["strategy"] == "tangency")
