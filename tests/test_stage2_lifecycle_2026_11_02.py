"""Stage two lifecycle without a model call: run_levels.resume_attempt over a stored attempt.
Cases: a plain resume of a finished attempt; a benchmark_fault attempt regraded from its saved module after the reference repair
(no model call), then resumed a SECOND time; a changed generation identity rejected before and after the regrade; a changed
reference after a successful regrade rejected; a regraded attempt that still fails gets its repair message saved; a repeated fault stops."""
import json
from pathlib import Path

import pytest

from llm_pipeline.stage2_codegen import run_levels as rl

NOW = {k: f"v-{k}" for k in rl.GEN_KEYS} | {"grader_code_sha256": "g1", "targets_sha256": "t1", "level_targets_sha256": "lt1"}


def _attempt(tmp_path: Path, outcome: str, settings: dict) -> Path:
    adir = tmp_path / "attempt0"
    adir.mkdir()
    (adir / "grade.json").write_text(json.dumps({"outcome": outcome, "failed": [], "message": "x"}))
    (adir / "record.json").write_text(json.dumps({"settings": settings, "outcome": outcome, "messages_after": [{"role": "assistant", "content": "code"}]}))
    (adir / "module.py").write_text("print('hello')\n")
    return adir


def _regrader(outcome: str, calls: list):
    def regrade(module, adir):
        calls.append(str(module))
        g = {"outcome": outcome, "failed": [] if outcome == "equivalent" else ["series x: 3 of 170 months differ"]}
        (adir / "grade.json").write_text(json.dumps(g))
        return g
    return regrade


def test_plain_resume_and_no_attempt():
    assert rl.resume_attempt(Path("/nonexistent/attempt9"), NOW, None, None) is None


def test_fault_regraded_once_then_resumed_a_second_time_without_a_model_call(tmp_path):
    adir = _attempt(tmp_path, "benchmark_fault", NOW)
    repaired = {**NOW, "targets_sha256": "t2", "level_targets_sha256": "lt2"}       # the reference repair changed the targets
    calls = []
    g, rec = rl.resume_attempt(adir, repaired, _regrader("equivalent", calls), lambda g: "fix it")
    assert g["outcome"] == "equivalent" and calls == [str(adir / "module.py")] and rec["regrade_settings"] == repaired
    assert rec["settings"] == NOW                                                 # the generation provenance kept
    g2, rec2 = rl.resume_attempt(adir, repaired, _regrader("equivalent", calls), lambda g: "fix it")   # the second resume
    assert g2["outcome"] == "equivalent" and len(calls) == 1                     # no second regrade, no model call


def test_changed_generation_identity_is_rejected_before_and_after_the_regrade(tmp_path):
    adir = _attempt(tmp_path, "benchmark_fault", NOW)
    other = {**NOW, "gen_code_sha256": "changed-prompts"}
    with pytest.raises(SystemExit, match="PILOTREUSE"):
        rl.resume_attempt(adir, other, _regrader("equivalent", []), lambda g: "")
    rl.resume_attempt(adir, NOW, _regrader("equivalent", []), lambda g: "")        # the regrade under the same identity
    with pytest.raises(SystemExit, match="PILOTREUSE"):
        rl.resume_attempt(adir, {**NOW, "feedback_sha256": "new repair text"}, _regrader("equivalent", []), lambda g: "")


def test_reference_changed_again_after_a_successful_regrade_is_rejected(tmp_path):
    adir = _attempt(tmp_path, "benchmark_fault", NOW)
    repaired = {**NOW, "level_targets_sha256": "lt2"}
    rl.resume_attempt(adir, repaired, _regrader("equivalent", []), lambda g: "")
    with pytest.raises(SystemExit, match="regraded"):
        rl.resume_attempt(adir, {**repaired, "level_targets_sha256": "lt3"}, _regrader("equivalent", []), lambda g: "")


def test_regraded_attempt_that_still_fails_keeps_its_repair_message_and_a_repeated_fault_stops(tmp_path):
    adir = _attempt(tmp_path, "benchmark_fault", NOW)
    g, rec = rl.resume_attempt(adir, NOW, _regrader("ran_but_wrong", []), lambda g: "please fix: " + g["failed"][0])
    assert g["outcome"] == "ran_but_wrong" and rec["messages_after"][-1] == {"role": "user", "content": "please fix: series x: 3 of 170 months differ"}
    assert json.loads((adir / "record.json").read_text())["messages_after"][-1]["role"] == "user"
    adir2 = _attempt(tmp_path / "b", "benchmark_fault", NOW) if (tmp_path / "b").mkdir() is None else None
    with pytest.raises(SystemExit, match="BENCHMARK FAULT persists"):
        rl.resume_attempt(adir2, NOW, _regrader("benchmark_fault", []), lambda g: "")


def test_old_records_without_the_new_fingerprint_keys_are_not_silently_accepted(tmp_path):
    adir = _attempt(tmp_path, "equivalent", {"model": "m"})                     # a record from before the fingerprint split
    with pytest.raises(SystemExit, match="PILOTREUSE"):
        rl.resume_attempt(adir, NOW, _regrader("equivalent", []), lambda g: "")
