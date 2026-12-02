import json
import pytest

from .offline import FictionalMarket, ScriptedReplies
from .run import run_pilot


@pytest.mark.parametrize("strategy,topup", [("spread", False), ("tangency", True)])
def test_four_complete_trajectories_share_one_opening_and_replay_without_calls(tmp_path, strategy, topup):
    adapter = ScriptedReplies(strategy, topup)
    evaluator = FictionalMarket()
    result = run_pilot(tmp_path, strategy, evaluator, adapter, 1)
    end = 8 + int(topup)
    assert result["excluded_from_production"] is True and result["repetition"] is None
    assert result["opening_trials"] == end and result["opening_finite"] == 8
    assert adapter.calls == (1 + int(topup)) + 2 * (64 - end)
    trial = end + 1
    def request(arm, i):
        return json.loads((tmp_path / f"requests/{arm}_{i:03d}.json").read_text())
    scalar, financial = request("scalar", trial), request("financial", trial)
    assert {k:v for k,v in financial.items() if k not in ("feedback_fields", "history")} == {k:v for k,v in scalar.items() if k != "history"}
    assert [{k:v for k,v in row.items() if k != "financial_report"} for row in financial["history"]] == scalar["history"]
    assert sum("financial_report" in r for r in financial["history"]) == 8
    if topup:
        blind = request("opening", 9)["history"]
        assert len(blind) == 7 and all(r["status"] == "EVALUATED" for r in blind)
        assert financial["history"][3]["error"] == scalar["history"][3]["error"] == "INVALID_CONFIGURATION"
    assert request("financial", trial + 1)["history"][-1]["proposal"] != request("scalar", trial + 1)["history"][-1]["proposal"]
    openings = []
    for arm, stats in result["arms"].items():
        assert stats["slots"] == 64 and stats["opening"]["end_slot"] == end
        rows = json.loads((tmp_path / (arm + ".json")).read_text())["rows"]
        openings.append([(r["proposal"], r["score_millionths"], r["error"]) for r in rows[:end]])
    assert all(op == openings[0] for op in openings)
    new_adapter = ScriptedReplies(strategy, topup)
    assert run_pilot(tmp_path, strategy, evaluator, new_adapter, 1) == result
    assert new_adapter.calls == 0


def test_internal_pilot_marks_only_real_run_mode_and_requires_matching_manifest(tmp_path):
    from .run import prepare_manifest
    from .calls import PilotCalls
    directory = tmp_path / "spread"
    directory.mkdir()
    ev = FictionalMarket()
    adapter = ScriptedReplies("spread")
    prepare_manifest(directory, "spread", ev, internal_pilot=True)
    meta = json.loads((directory / "manifest.json").read_text())
    assert meta["repetition"] == 1 and meta["excluded_from_production"] is False
    with pytest.raises(RuntimeError, match="Existing record differs"):
        prepare_manifest(directory, "spread", ev, internal_pilot=False)
    stop = tmp_path / "STOP_rep01"
    calls = PilotCalls(directory, adapter, 5, stop_path=stop)
    stop.touch()
    with pytest.raises(SystemExit, match="Graceful stop"):
        calls.call("opening", b"never dispatched", 1)
    assert adapter.calls == 0 and not list((directory / "intents").glob("*.json"))
