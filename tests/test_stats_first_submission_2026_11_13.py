"""For the two information levels the statistics count the first submission of a run as its result; a pass
reached only after error-only repair is kept beside it and does not count in the comparison of the levels."""
import importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stats_stage2", ROOT / "tools/stats_stage2_2026_10_25.py")
stats = importlib.util.module_from_spec(spec); spec.loader.exec_module(stats)


def run(tmp_path, source, outcomes):
    d = tmp_path / "l1" / "model" / "oracle_1" / source / "row12" / "run1"
    for k, o in enumerate(outcomes):
        (d / f"attempt{k}").mkdir(parents=True)
        (d / f"attempt{k}" / "grade.json").write_text(json.dumps({"outcome": o, "passes_at_99": o == "equivalent", "passes_at_127": o == "equivalent"}))
    return d


def test_a_pass_after_repair_is_not_a_first_submission_pass(tmp_path):
    a, b = stats.AB_SOURCES
    repaired = stats.score_run(run(tmp_path, a, ["crashed", "equivalent"]))
    direct = stats.score_run(run(tmp_path, b, ["equivalent"]))
    assert repaired["passes"] is False and repaired["passes_after_repair"] is True and repaired["first_pass"] == 1 and repaired["passes_99"] is False
    assert direct["passes"] is True and direct["passes_after_repair"] is True and direct["first_pass"] == 0


def test_other_conditions_keep_the_best_attempt_rule(tmp_path):
    old = stats.score_run(run(tmp_path, "ledger", ["crashed", "equivalent"]))
    assert old["passes"] is True
