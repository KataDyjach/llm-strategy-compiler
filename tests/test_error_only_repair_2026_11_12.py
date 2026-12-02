"""Error-only repair for the frozen conditions: a program that stopped is given its own error message and may answer
again, at most three times; a program that ran is told nothing and the run ends; a fault while grading is not sent. The production
loop of run_levels.one_task is run with the model, the server and the grader replaced (the harness of
tests/test_stage2_mock_generation_2026_11_02.py); run_l1.py holds the same three insertions, checked by text."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from llm_pipeline.stage2_codegen import ab_spec

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mock_generation", ROOT / "tests/test_stage2_mock_generation_2026_11_02.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
harness = M.harness

CRASH = {"outcome": "crashed", "check": "execution", "message": "KeyError: 'saleq'", "share_within_tolerance": 0.0}
WRONG = {"outcome": "ran_but_wrong", "failed": ["series a: 3 of 170 months differ"], "share_within_tolerance": 0.9}
GRADING = {"outcome": "crashed", "check": "grading", "message": "the result could not be graded: ValueError", "share_within_tolerance": 0.0}
CODE = f"```python\n{M.CODE}```"


def args(source="frozen_b", max_repairs=3):
    return NS(model="claude-haiku-5-5", oracle="oracle_1", source=source, level="L2", max_repairs=max_repairs, temperature=None, runs=1, budget_usd=10.0)


def run_dir(tmp_path, source):
    return tmp_path / "results" / "l2" / "claude-haiku-5-5" / "oracle_1" / source / "run1"


def user_texts(record):
    out = []
    for m in record["messages_after"]:
        if m["role"] == "user":
            out += [m["content"]] if isinstance(m["content"], str) else [b.get("text", "") for b in m["content"] if isinstance(b, dict) and b.get("type") == "text"]
    return out


def test_a_program_that_stopped_gets_its_own_error_and_may_answer_again(harness, tmp_path):
    h = harness
    h.replies += [M.text_reply(CODE), M.text_reply(CODE)]
    h.grades += [CRASH, M.EQUIV]
    res = h.run(args())
    assert res["final"] == "equivalent" and res["attempts"] == 2 and len(h.created) == 2
    rec0 = json.loads((run_dir(tmp_path, "frozen_b") / "attempt0" / "record.json").read_text())
    rec1 = json.loads((run_dir(tmp_path, "frozen_b") / "attempt1" / "record.json").read_text())
    assert rec0["outcome"] == "crashed" and rec0["repair_sent"] is True and rec1["repair_sent"] is False
    sent = [t for t in user_texts(rec1) if "produced no valid result" in t]
    assert sent == ["Your reply produced no valid result. Check: execution. KeyError: 'saleq'. "
                    "Correct this and return the complete program in a single Python code block."]
    assert not any("does not match" in t or "TEXT GAP" in t for t in user_texts(rec1))


@pytest.mark.parametrize("source", ["frozen_a", "frozen_b"])
def test_a_program_that_ran_is_told_nothing_and_the_run_ends(harness, tmp_path, source):
    h = harness
    h.replies += [M.text_reply(CODE), M.text_reply(CODE)]
    h.grades += [WRONG, M.EQUIV]
    res = h.run(args(source))
    assert res["final"] == "failed" and res["attempts"] == 1 and len(h.created) == 1
    rec = json.loads((run_dir(tmp_path, source) / "attempt0" / "record.json").read_text())
    assert rec["repair_sent"] is False and user_texts(rec) == [ab_spec.OPENING]
    assert not (run_dir(tmp_path, source) / "attempt1").exists()
    n = len(h.created)
    again = h.run(args(source))                                  # a second start makes no call and ends the same way
    assert again["final"] == "failed" and again["attempts"] == 1 and len(h.created) == n


def test_a_fault_while_grading_is_not_sent(harness, tmp_path):
    h = harness
    h.replies += [M.text_reply(CODE), M.text_reply(CODE)]
    h.grades += [GRADING, M.EQUIV]
    res = h.run(args())
    assert res["final"] == "failed" and res["attempts"] == 1 and len(h.created) == 1


def test_at_most_three_repairs(harness, tmp_path):
    h = harness
    h.replies += [M.text_reply(CODE)] * 5
    h.grades += [CRASH] * 5
    res = h.run(args())
    assert res["final"] == "failed" and res["attempts"] == 4 and len(h.created) == 4
    last = json.loads((run_dir(tmp_path, "frozen_b") / "attempt3" / "record.json").read_text())
    assert last["repair_sent"] is False


def test_zero_repairs_still_means_first_attempts_only(harness, tmp_path):
    h = harness
    h.replies += [M.text_reply(CODE), M.text_reply(CODE)]
    h.grades += [CRASH, M.EQUIV]
    res = h.run(args(max_repairs=0))
    assert res["final"] == "failed" and res["attempts"] == 1 and len(h.created) == 1


def test_the_route_accepts_none_to_three_repairs_for_the_frozen_conditions_only():
    for source in ab_spec.FROZEN:
        for k in range(4):
            if ab_spec.fingerprint(source) == ab_spec.FROZEN[source]:
                ab_spec.validate_generation(NS(source=source, oracle="oracle_1", max_repairs=k))
        for bad in (NS(source=source, oracle="oracle_1", max_repairs=4), NS(source=source, oracle="oracle_2", max_repairs=0)):
            with pytest.raises(SystemExit):
                ab_spec.validate_generation(bad)
    for source in ab_spec.OVERLAY_SOURCES:
        with pytest.raises(SystemExit):
            ab_spec.validate_generation(NS(source=source, oracle="oracle_1", max_repairs=1))
        assert ab_spec.repair_message(source, CRASH) is None
    assert ab_spec.repair_message("frozen_a", WRONG) is None and ab_spec.repair_message("frozen_a", GRADING) is None


def test_the_repair_message_says_nothing_about_the_reference():
    text = ab_spec.repair_message("frozen_a", CRASH)
    for word in ("reference", "differ", "month", "match", "TEXT GAP"):
        assert word not in text


def test_both_runners_hold_the_same_loop():
    for name in ("run_l1.py", "run_levels.py"):
        text = (ROOT / "llm_pipeline/stage2_codegen" / name).read_text()
        assert text.count("if attempt < args.max_repairs and ab_spec.reply_can_be_followed(messages) else None)") == 1, name
        assert text.count("repair = (ab_spec.repair_message(args.source, g)") == 1, name
        assert text.count('if args.source in ab_spec.SOURCES and not repair:') == 1, name
        assert text.count('if args.source in ab_spec.SOURCES and not rec.get("repair_sent"):') == 1, name


# ---------------------------------------------------------------------------------------------- the L1 loop (run_l1.one_task)
@pytest.fixture
def l1(tmp_path, monkeypatch):
    """run_l1.one_task with the model, the server, the grader and the spend file replaced (the 25 characteristic tasks use this loop)."""
    import asyncio
    from llm_pipeline.stage2_codegen import grader_l1
    from llm_pipeline.stage2_codegen import run_l1 as r1
    replies, grades, created = [], [], []
    monkeypatch.setattr(r1, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(r1, "SPEND", tmp_path / "spend.json")
    monkeypatch.setattr(r1, "settings", lambda a: dict(M.SETTINGS))
    monkeypatch.setattr(r1, "cost", lambda model, u: 0.01)

    async def create(client, **kw):
        created.append(kw)
        return replies.pop(0)

    def grade(module, row, files, workdir, oracle="oracle_1"):
        g = grades.pop(0)
        (workdir / "grade.json").write_text(json.dumps(g))
        return g

    monkeypatch.setattr(r1, "create_with_retry", create)
    monkeypatch.setattr(grader_l1, "grade_module", grade)
    session = M.FakeSession()

    def run(source, max_repairs=3):
        a = NS(model="claude-haiku-5-5", oracle="oracle_1", source=source, max_repairs=max_repairs, temperature=None, runs=1, budget_usd=10.0, cross_grade=False)
        return asyncio.run(r1.one_task(session, object(), a, 12, 1, [{"name": "t", "description": "", "input_schema": {}}], a.budget_usd))
    return NS(replies=replies, grades=grades, created=created, run=run, base=tmp_path / "results" / "claude-haiku-5-5" / "oracle_1")


L1_CRASH = {"outcome": "crashed", "check": "execution", "message": "KeyError: 'ret_vw'"}
L1_WRONG = {"outcome": "ran_but_wrong", "differ": 5, "share_within_tolerance": 0.9, "first_months_differing": ["2003-07"], "months_differing": 3}
L1_EQUIV = {"outcome": "equivalent", "differ": 0, "share_within_tolerance": 1.0}


def test_l1_loop_a_stopped_program_is_repaired(l1):
    l1.replies += [M.text_reply(CODE), M.text_reply(CODE)]
    l1.grades += [L1_CRASH, L1_EQUIV]
    res = l1.run("frozen_a")
    assert res["final"] == "equivalent" and res["attempts"] == 2 and len(l1.created) == 2
    rec1 = json.loads((l1.base / "frozen_a" / "row12" / "run1" / "attempt1" / "record.json").read_text())
    assert [t for t in user_texts(rec1) if "produced no valid result" in t] == [
        "Your reply produced no valid result. Check: execution. KeyError: 'ret_vw'. "
        "Correct this and return the complete program in a single Python code block."]


def test_l1_loop_a_program_that_ran_is_told_nothing(l1):
    l1.replies += [M.text_reply(CODE), M.text_reply(CODE)]
    l1.grades += [L1_WRONG, L1_EQUIV]
    res = l1.run("frozen_a")
    assert res["final"] == "failed" and res["attempts"] == 1 and len(l1.created) == 1
    rec = json.loads((l1.base / "frozen_a" / "row12" / "run1" / "attempt0" / "record.json").read_text())
    assert rec["repair_sent"] is False and user_texts(rec) == [ab_spec.OPENING]
    again = l1.run("frozen_a")
    assert again["final"] == "failed" and again["attempts"] == 1 and len(l1.created) == 1


def test_paths_of_this_computer_do_not_reach_the_model():
    here = str(ab_spec.ROOT)
    crash = {"outcome": "crashed", "check": "output", "message": "an output file is missing or unreadable: FileNotFoundError: [Errno 2] No such file "
             f"or directory: '{here}/results/stage2/l2/claude-sonnet-5-5/oracle_1/frozen_a/run1/attempt0/output/prepared_panel.parquet'"}
    text = ab_spec.repair_message("frozen_a", crash)
    assert "'/output/prepared_panel.parquet'" in text
    for word in (here, "frozen_a", "oracle_1", "results/stage2", "attempt0"):
        assert word not in text
    assert ab_spec.sandbox_paths('File "/work/module.py", line 8') == 'File "/work/module.py", line 8'


# ------------------------------------------------------------- after the independent audit of 12 Nov (audit_error_repair_2026-11-12.md)
def test_a_missing_output_file_at_a_level_names_the_file_and_no_folder_of_this_computer(tmp_path):
    from llm_pipeline.stage2_codegen import run_levels as rl
    deep = tmp_path / ("a long folder name with spaces " * 6) / "results" / "stage2" / "l2" / "claude-sonnet-5-5" / "oracle_1" / "frozen_a" / "run2" / "attempt0" / "output"
    deep.mkdir(parents=True)
    g = rl._compare_level("L2", deep, tmp_path / "targets")
    assert g["outcome"] == "crashed" and g["check"] == "output"
    text = ab_spec.repair_message("frozen_a", g)
    assert "/output/prepared_panel.parquet" in text
    for word in ("frozen_a", "oracle_1", "long folder", "results", str(tmp_path)):
        assert word not in text, word


def test_the_sentence_fits_a_reply_without_a_program_and_an_exit_without_a_message():
    no_code = ab_spec.repair_message("frozen_b", {"outcome": "crashed", "check": "no code", "message": "the reply contained no ```python code block"})
    assert no_code == ("Your reply produced no valid result. Check: no code. the reply contained no ```python code block. "
                       "Correct this and return the complete program in a single Python code block.")
    silent = ab_spec.repair_message("frozen_b", {"outcome": "crashed", "check": "execution", "message": ""})
    assert "Check: execution. The program ended without an error message. Correct this" in silent


def test_no_repair_after_a_reply_without_content_or_with_reasoning_only(harness, tmp_path):
    assert ab_spec.reply_can_be_followed([{"role": "assistant", "content": []}]) is False
    assert ab_spec.reply_can_be_followed([{"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": "s"}]}]) is False
    assert ab_spec.reply_can_be_followed([{"role": "assistant", "content": [{"type": "text", "text": "  "}]}]) is False
    assert ab_spec.reply_can_be_followed([{"role": "assistant", "content": [{"type": "text", "text": "no program here"}]}]) is True
    assert ab_spec.reply_can_be_followed([{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]}]) is True
    h = harness
    h.replies += [NS(id="m", model="stub", usage=M.Usage(), stop_reason="end_turn", content=[]), M.text_reply(CODE)]
    res = h.run(args())
    assert res["final"] == "failed" and res["attempts"] == 1 and len(h.created) == 1
    rec = json.loads((run_dir(tmp_path, "frozen_b") / "attempt0" / "record.json").read_text())
    assert rec["outcome"] == "crashed" and rec["repair_sent"] is False


def test_a_grade_without_a_record_is_set_aside_and_the_attempt_made_again(harness, tmp_path):
    h = harness
    adir = run_dir(tmp_path, "frozen_b") / "attempt0"
    adir.mkdir(parents=True)
    (adir / "grade.json").write_text(json.dumps(CRASH))
    h.replies += [M.text_reply(CODE)]
    h.grades += [M.EQUIV]
    res = h.run(args())
    assert res["final"] == "equivalent" and res["attempts"] == 1 and len(h.created) == 1
    assert list(adir.glob("grade_orphan_*.json"))


def test_at_equal_share_the_best_attempt_is_one_that_ran(tmp_path):
    from llm_pipeline.stage2_codegen import run_l1 as r1
    for k, g in enumerate([{"outcome": "crashed", "check": "execution"}, {"outcome": "ran_but_wrong", "share_within_tolerance": 0.0}]):
        (tmp_path / f"attempt{k}").mkdir()
        (tmp_path / f"attempt{k}" / "grade.json").write_text(json.dumps(g))
    assert r1.run_score(tmp_path)["best_attempt"] == 1
