import json
from pathlib import Path
import pytest
from . import claude_three_runs as series


def make_result(rep, strategy):
    scores = {"financial": {4: 120, 5: 100, 6: 70}[rep], "scalar": 100,
              "random_llm_start": 10, "tpe_llm_start": 110}
    return {"purpose": series.ROLE, "excluded_from_production": False, "repetition": rep,
            "api_usage": {"usd": 3}, "external_model_calls": 113,
            "arms": {name: {"slots": 64, "incumbents": {"64": {"score_millionths": score,
                     "slot": 12, "config": {"factors": 1}}}} for name, score in scores.items()}}


def test_cohort_contrasts_retain_all_repetitions_and_show_missing_pairs():
    r = {i: {s: make_result(i, s) for s in series.followon.STRATEGIES} for i in series.REPS}
    r[6]["tangency"]["arms"]["scalar"]["incumbents"]["64"] = None
    both = series.analyze(r)
    x = both["spread"]["paired_contrasts"]["financial_minus_scalar"]
    assert x["differences_millionths_in_repetition_order"] == [20, 0, -30]
    assert [x[k] for k in ("wins", "ties", "losses", "pairs_with_scores")] == [1, 1, 1, 3]
    assert x["median_difference"] == 0 and x["mean_difference"] == pytest.approx(-10 / 3e6)
    y = both["tangency"]["paired_contrasts"]["financial_minus_scalar"]
    assert y["pairs_with_scores"] == 2 and y["differences_millionths_in_repetition_order"][-1] is None
    assert all(len(port["endpoints"]) == 12 for port in both.values())
    assert [b["replicate"] for b in series.cohort()["blocks"]] == [4, 5, 6]
    assert len(series.cohort()["arms"]) == 4
    r[4]["spread"]["arms"]["scalar"]["slots"] = 63
    with pytest.raises(RuntimeError, match="Incomplete"):
        series.analyze(r)


def test_queue_stops_on_error_and_enforces_lock(tmp_path, monkeypatch):
    class E:
        version = "mock"
    monkeypatch.setattr(series, "preflight", lambda *args: "mock-version")
    monkeypatch.setattr(series.recovery, "verify_pin", lambda p: None)
    calls = []
    fail_rep = 5
    def run(archive, rep, opening, evaluator, factory, cap, role):
        calls.append(rep)
        assert opening == "llm" and cap == 10 and role == "confirmatory"
        assert (tmp_path / series.SERIES / "cohort_plan.json").is_file()
        if fail_rep == rep:
            raise RuntimeError("Mock interrupted delivery")
        for strategy in series.followon.STRATEGIES:
            folder = archive / series.block(rep) / strategy
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "result.json").write_text(json.dumps(make_result(rep, strategy)))
    monkeypatch.setattr(series.followon, "_run_repetition", run)
    with pytest.raises(RuntimeError, match="interrupted"):
        series.run_series(tmp_path, E())
    assert calls == [4,5]
    series.stop(tmp_path)
    fail_rep = None
    with pytest.raises(SystemExit, match="STOP"):
        series.run_series(tmp_path, E())
    with series.followon.repetition_lock(tmp_path / series.SERIES):
        with pytest.raises(RuntimeError, match="Another writer"):
            series.run_series(tmp_path, E(), resume=True)
    series.run_series(tmp_path, E(), resume=True)
    assert calls == [4,5,4,5,6]
    assert series.recovery.read(tmp_path / series.SERIES / "search_results.json")["estimated_usd"] == 18
