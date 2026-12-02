"""Apply one locked search design to a later panel and retain each method's selection."""
from __future__ import annotations

from collections import defaultdict
from importlib.metadata import version
from itertools import chain, combinations
from pathlib import Path

from llm_pipeline.stage3_search.evaluator import catalogue, config as C
from llm_pipeline.stage3_search.evaluator.model import ModelPath

from . import engine, reporting

BOOTSTRAP_SEED = 20261127
BOOTSTRAP_DRAWS = 10_000


def reporting_contract():
    directory = Path(__file__).resolve().parent
    source = ("__init__.py", "__main__.py", "engine.py", "reporting.py", "selection.py", "study.py")
    return {
        "later_source_sha256": {name: C.sha256_file(directory / name) for name in source},
        "search_evaluator_sha256": C.code_fingerprint(),
        "environment": {**C.environment(), **{name: version(name) for name in ("scikit-learn", "pyarrow")}},
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "block_lengths_months": [6, 3, 12],
        "numerical_threads": 1,
    }


def _key(row):
    if row["config"] is None or row["score_millionths"] is None:
        return None
    return catalogue.key(row["strategy"], row["config"])


def _paired_results(records, references, results, strategy, draws):
    complete = {
        key: item["rows"] for key, item in results.items()
        if item["strategy"] == strategy and len(item["rows"]) == 80
    }
    reference_rows = [r for r in references if r["strategy"] == strategy]
    groups = defaultdict(list)
    for record in records:
        if record["strategy"] == strategy:
            groups[(record["block"], record["replicate"], record["checkpoint"])].append(record)
    contrasts = []
    pairs = set()
    for (block, replicate, checkpoint), rows in groups.items():
        selections_and_references = ((r, ref) for r in rows for ref in reference_rows)
        for left, right in chain(combinations(rows, 2), selections_and_references):
            a, b = left["key"], right["key"]
            available = a in complete and b in complete
            if available:
                pairs.add((a, b))
            contrasts.append({
                "block": block, "replicate": replicate, "checkpoint": checkpoint,
                "left_arm": left["arm"], "right_arm": right["arm"], "left_key": a, "right_key": b,
                "has_two_complete_series": available,
            })
    return {
        "contrasts": contrasts,
        "intervals": (reporting.paired_intervals(complete, sorted(pairs), seed=BOOTSTRAP_SEED, draws=draws)
                      if complete else None),
    }


def evaluate_selections(panel, lock, *, draws=BOOTSTRAP_DRAWS):
    """Deduplicate financial calculations only. Keep duplicate selections in the analysis."""
    synthetic = panel.fingerprint.get("synthetic") is True
    if not synthetic and draws != BOOTSTRAP_DRAWS:
        raise ValueError("Real evaluation uses the prespecified bootstrap draw count")
    all_rows = lock["selections"] + lock["references"]
    configs = {}
    for row in all_rows:
        key = _key(row)
        if key is None:
            continue
        expected = row["score_millionths"]
        if key in configs and configs[key]["score_millionths"] != expected:
            raise ValueError("Identical search selections have inconsistent scores")
        configs[key] = row

    replay = engine.LaterReplay(panel)
    calculated = {}
    for key, row in sorted(configs.items(), key=lambda item: ModelPath.of(item[1]["config"]).key):
        observation = engine.evaluate_later(panel, row["strategy"], row["config"], replay=replay)
        if observation["search_score_millionths"] != row["score_millionths"]:
            raise ValueError(f"Search-period replay differs from the locked score for {key}")
        later = observation["rows"]
        if len(observation["search_rows"]) != 76 or (observation["error"] is None and len(later) != 80):
            raise ValueError("A successful replay is missing required monthly observations")
        calculated[key] = {
            **observation, "strategy": row["strategy"], "configuration": row["config"],
            "search_summary": reporting.summarize(observation["search_rows"], period="search"),
            "later_summary": reporting.summarize(later) if len(later) == 80 else None,
        }

    def annotated(row):
        key = _key(row)
        return {
            **row, "key": key,
            "error": calculated[key]["error"] if key else row.get("error") or "NO_FINITE_SEARCH_SELECTION",
        }

    selections = [annotated(row) for row in lock["selections"]]
    references = [annotated(row) for row in lock["references"]]
    aggregate_input = [
        {**row, "method": row["arm"], "return_scaling": row["config"]["return_scaling"] if row["config"] else None,
         "summary": calculated[row["key"]]["later_summary"] if row["key"] else None}
        for row in selections
    ]
    return {
        "data_kind": "synthetic" if synthetic else "locked historical evaluation",
        "selection_evaluator_version": lock["evaluator_version"],
        "panel_provenance": panel.fingerprint,
        "reporting_contract": reporting_contract(), "actual_bootstrap_draws": draws,
        "primary_checkpoint": 64, "selections": selections, "references": references,
        "configurations": calculated, "group_summaries": reporting.aggregate(aggregate_input),
        "uncertainty": {s: _paired_results(selections, references, calculated, s, draws)
                        for s in ("spread", "tangency")},
    }
