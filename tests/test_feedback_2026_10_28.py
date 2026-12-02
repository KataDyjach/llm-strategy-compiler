"""The L1 repair message names the first differing month only, and both repair messages carry the specification sentence and the TEXT GAP flag (the flag only after a crash)."""
import re

from llm_pipeline.stage2_codegen import grader_l1, run_levels


def _wrong_grade():
    return {"outcome": "ran_but_wrong", "check": "values", "bond_months_in_oracle_column": 1000, "differ": 50, "max_differ": 1,
            "differ_value": 10, "median_relative_deviation_where_differ": 0.5, "missing_in_result_where_oracle_has_value": 20,
            "value_in_result_where_oracle_missing": 20, "months_differing": 7,
            "first_months_differing": ["2010-01", "2010-02", "2010-03", "2010-04", "2010-05"], "spearman_within_month_median": 0.9}


def test_l1_values_message_names_first_month_only_and_carries_sentence_and_flag():
    m = grader_l1.feedback(_wrong_grade())
    assert "(the first: 2010-01)" in m
    assert "2010-02" not in m and "2010-05" not in m
    assert re.findall(r"\d{4}-\d{2}", m) == ["2010-01"]
    assert m.endswith(grader_l1.FEEDBACK_SENTENCE + " " + grader_l1.FEEDBACK_FLAG)
    assert "cusip" not in m.lower()


def test_l1_values_message_with_no_months():
    g = _wrong_grade(); g["first_months_differing"] = []; g["months_differing"] = 0
    assert "(the first: none)" in grader_l1.feedback(g)


def test_l1_crash_message_carries_flag_only():
    m = grader_l1.feedback({"outcome": "crashed", "check": "execution", "message": "NameError: x"})
    assert m.endswith(grader_l1.FEEDBACK_FLAG) and grader_l1.FEEDBACK_SENTENCE not in m


def test_l1_unique_keys_message_carries_both():
    m = grader_l1.feedback({"outcome": "ran_but_wrong", "check": "unique keys", "message": "duplicate (cusip, date) keys"})
    assert m.endswith(grader_l1.FEEDBACK_SENTENCE + " " + grader_l1.FEEDBACK_FLAG)


def test_level_messages():
    m = run_levels.feedback({"outcome": "ran_but_wrong", "failed": ["total_r2 differs by 0.01", "gamma procrustes 0.2"]})
    assert m.endswith(grader_l1.FEEDBACK_SENTENCE + " " + grader_l1.FEEDBACK_FLAG) and "total_r2 differs by 0.01" in m
    c = run_levels.feedback({"outcome": "crashed", "check": "execution", "message": "KeyError"})
    assert c.endswith(grader_l1.FEEDBACK_FLAG) and grader_l1.FEEDBACK_SENTENCE not in c


def test_text_gap_recorded_in_both_runners():
    """The runners record whether the reply flagged a gap (record.json text_gap)."""
    from pathlib import Path
    for f in ("run_l1.py", "run_levels.py"):
        s = Path(__file__).resolve().parents[1].joinpath("llm_pipeline/stage2_codegen", f).read_text()
        assert 'record["text_gap"] = grader_l1.TEXT_GAP in (text or "")' in s
    assert grader_l1.TEXT_GAP == "TEXT GAP" and grader_l1.TEXT_GAP in grader_l1.FEEDBACK_FLAG
