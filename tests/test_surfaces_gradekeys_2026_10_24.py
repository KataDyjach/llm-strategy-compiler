"""Grading keys and what the model is shown: one test per place the rule touches."""
import asyncio
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import grader_l1 as g  # noqa: E402


def _keys():
    return pd.DataFrame({"cusip": ["A", "A", "B", "C"],
                         "date": pd.to_datetime(["2010-01-31", "2010-02-28", "2010-01-31", "2010-01-31"])})


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.setattr(g, "_PANEL_KEYS", [_keys()])


def _write(tmp_path, name, df):
    p = tmp_path / name
    df.to_parquet(p)
    return p


def test_gradekeys_absent_target_key_is_graded_as_no_value(panel, tmp_path):
    tgt = _write(tmp_path, "t.parquet", pd.DataFrame({"cusip": ["A", "B"], "date": pd.to_datetime(["2010-01-31", "2010-01-31"]),
                                                      "value": [1.0, 2.0]}))
    # result gives a value on C (absent from the answer file): that is a value where the oracle has none
    res = _write(tmp_path, "r.parquet", pd.DataFrame({"cusip": ["A", "B", "C"], "date": pd.to_datetime(["2010-01-31"] * 3),
                                                      "value": [1.0, 2.0, 5.0]}))
    r = g.compare(res, tgt, pass_share=1.0)
    assert r["bond_months_in_oracle_column"] == 4          # every panel key graded
    assert r["value_in_result_where_oracle_missing"] == 1
    assert r["outcome"] == "ran_but_wrong"


def test_gradekeys_answer_rows_off_panel_are_not_graded(panel, tmp_path):
    tgt = _write(tmp_path, "t.parquet", pd.DataFrame({"cusip": ["A", "Z"], "date": pd.to_datetime(["2010-01-31", "2010-01-31"]),
                                                      "value": [1.0, 9.0]}))
    res = _write(tmp_path, "r.parquet", pd.DataFrame({"cusip": ["A"], "date": pd.to_datetime(["2010-01-31"]), "value": [1.0]}))
    r = g.compare(res, tgt, pass_share=1.0)
    assert r["outcome"] == "equivalent" and r["bond_months_in_oracle_column"] == 4


@pytest.mark.parametrize("kind", ["period", "tz", "string"])
def test_any_date_format_is_graded(panel, tmp_path, kind):
    tgt = _write(tmp_path, "t.parquet", pd.DataFrame({"cusip": ["A"], "date": pd.to_datetime(["2010-01-31"]), "value": [1.0]}))
    d = pd.to_datetime(["2010-01-15"])
    col = {"period": pd.PeriodIndex(d, freq="M"), "tz": d.tz_localize("UTC"), "string": ["2010-01-15"]}[kind]
    res = pd.DataFrame({"cusip": ["A"], "date": col, "value": [1.0]})
    if kind == "period":                                     # parquet cannot store periods: test the converter itself
        out = g._to_month_end(res["date"])
        assert out.iloc[0] == pd.Timestamp("2010-01-31")
        return
    r = g.compare(_write(tmp_path, "r.parquet", res), tgt, pass_share=1.0)
    assert r["outcome"] == "equivalent"


def test_clean_error_keeps_the_module_line():
    tb = "\n".join(["Traceback (most recent call last):", '  File "/work/module.py", line 42, in build',
                    "    x = df.groupby(k).apply(f)"] + [f'  File "/opt/pandas/core/x{i}.py", line {i}' for i in range(10)]
                   + ["KeyError: 'amt'"])
    out = g._clean_error(tb)
    assert "module.py\", line 42" in out and "KeyError" in out


def test_repair_text_agrees_with_task_line():
    src = (ROOT / "llm_pipeline/stage2_codegen/grader_l1.py").read_text()
    assert "(definition, window, lag, units, sample)" not in src
    assert "the value is dated at the bond-month itself" in src


def test_system_states_the_limits_and_no_code_reasons():
    src = (ROOT / "llm_pipeline/stage2_codegen/run_l1.py").read_text()
    assert "at most 15 replies, the final reply with the program included" in src
    assert "MAX_TOOL_ROUNDS = 15" in src
    assert '"STAGE2_TASK": "L1"' in src
    assert '"STAGE2_TASK": args.level' in (ROOT / "llm_pipeline/stage2_codegen/run_levels.py").read_text()   # the level task is the runner's


def _server(task):
    os.environ["STAGE2_TASK"] = task
    import llm_pipeline.stage2_codegen.spec_server.server as s
    return importlib.reload(s)


def test_server_returns_reasons_and_hides_levels_from_l1():
    s = _server("L1")
    try:
        info = s.server_info()
        assert set(info) == {"oracle"}
        r = s.get_data_contract("L2", info["oracle"])
        assert isinstance(r, dict) and "not available in this task" in r["error"]
        bad = s.get_data_contract("no such row", info["oracle"])
        assert isinstance(bad, dict) and "error" in bad
        # the MCP layer sees the original signature and returns the reason as content, not an exception
        tools = asyncio.run(s.mcp.list_tools())
        assert {t.name for t in tools} >= {"server_info", "get_data_contract"}
        out = asyncio.run(s.mcp.call_tool("get_data_contract", {"name": "L3", "oracle": info["oracle"]}))
        assert "not available in this task" in str(out)
        for tool, a in [("list_characteristics", {"oracle": "oracle_9"}), ("get_characteristic", {"name": "nope", "oracle": info["oracle"]}),
                        ("get_strategy_section", {"section": "nope", "oracle": info["oracle"]})]:
            out = str(asyncio.run(s.mcp.call_tool(tool, a)))
            assert "error" in out.lower() and "Error executing tool" not in out, (tool, out[:300])
        s2 = _server("levels")
        assert "error" not in str(s2.get_data_contract("L2", info["oracle"]))[:200]
        s3 = _server("L3")                                          # a level task sees its own contract only
        assert "error" not in str(s3.get_data_contract("L3", info["oracle"]))[:200]
        assert "not available in it" in str(s3.get_data_contract("L2", info["oracle"]))
    finally:
        os.environ.pop("STAGE2_TASK", None)
        _server("levels")


def test_every_column_named_like_a_pandas_attribute_is_noted():
    """The at/lt clash (6 version 1 crashes) is covered for every file of the served schema."""
    import json
    s = json.loads((ROOT / "data/stage2_l1/schema.json").read_text())
    seen = 0
    for f, v in s.items():
        cols = v["columns"] if isinstance(v.get("columns"), dict) else {}
        for c in cols:
            if c.isidentifier() and hasattr(pd.DataFrame, c):
                seen += 1
                assert "pandas DataFrame attribute" in v.get("column_notes", {}).get(c, ""), (f, c)
    assert seen >= 6


def test_both_runners_state_the_limits_and_that_no_code_runs():
    """run_l1 and run_levels tell the model the same limits (334 version 1 calls to tools that do not exist)."""
    from llm_pipeline.stage2_codegen import run_l1, run_levels
    for sysmsg in (run_l1.SYSTEM, run_levels.SYSTEM):
        assert "at most 15 replies" in sysmsg and "You cannot run code" in sysmsg
    assert run_l1.MAX_TOOL_ROUNDS == 15 and run_l1.MAX_TOKENS == 32000


def test_every_timestamp_column_states_its_resolution():
    import json
    s = json.loads((ROOT / "data/stage2_l1/schema.json").read_text())
    n = 0
    for f, v in s.items():
        cols = v["columns"] if isinstance(v.get("columns"), dict) else {}
        for c, t in cols.items():
            if str(t).startswith("timestamp["):
                n += 1
                assert "resolution" in v.get("column_notes", {}).get(c, ""), (f, c)
    assert n >= 11


def test_level_grader_sharpe_is_the_oracles_sharpe():
    """The level grader's gross Sharpe uses the oracle's own formula (divisor N, sharpe.m line 31)."""
    sys.path.insert(0, str(ROOT / "reference_pipeline"))
    from utils import annualised_sharpe
    from llm_pipeline.stage2_codegen import grader_levels
    x = np.array([0.01, -0.02, 0.03, 0.005, 0.012, -0.004, 0.02])
    assert abs(grader_levels._sharpe(x) - annualised_sharpe(x)) < 1e-12


def test_level_texts_state_the_code_timing():
    from llm_pipeline.stage2_codegen.levels import CONTRACT
    # the cost and book rules are in the specification, not in the task text; the text names the sections
    assert "the transaction cost of the evaluation section, charged on the" in CONTRACT["L4"]["output"]
    assert "empty only in a month for which the specification defines no net return" in CONTRACT["L4"]["output"]
    assert "already carries the characteristics dated t minus one" in CONTRACT["L3"]["output"] and "the out-of-sample month the refit predicts" in CONTRACT["L3"]["output"]


def test_level_audit_fixes():
    """Level audit of 24 Oct (data/_build/audit_levels_l2_l4_l5_2026-10-24.md): H2, M1, M2, M3, M4 and the level schemas' notes."""
    src = (ROOT / "llm_pipeline/stage2_codegen/run_levels.py").read_text()
    assert "shutil.rmtree(base)" in src                                  # H2
    assert "factors_oos.parquet: {c}" in src and "train_factors.parquet: {c}" in src   # M3
    assert "the chain's monthly.csv could not be graded" in src          # M4
    from llm_pipeline.stage2_codegen.levels import CONTRACT
    assert "actual = the bond's scaled return" in CONTRACT["L4"]["output"]   # M1
    from llm_pipeline.stage2_codegen.schema_notes import COLUMN_NOTES
    assert "'F' fixed" in COLUMN_NOTES["fisd_universe.parquet"]["coupon_type"]   # M2
    assert "annotate(schema[lv]" in (ROOT / "llm_pipeline/stage2_codegen/make_level_inputs.py").read_text()


def test_after_refit_decisions_25_oct():
    """The IPCA note, the 'assumptions' source, and the nullable-integer / category notes."""
    from llm_pipeline.stage2_codegen.levels import CONTRACT
    assert "does not accept both a starting Gamma and starting factors in one call" in CONTRACT["L3"]["output"]   # SHARED i: no warm start named
    from llm_pipeline.stage2_codegen import run_l1
    assert "# ASSUMPTIONS" in run_l1.ASSUMPTIONS_TEXT and "# END ASSUMPTIONS" in run_l1.ASSUMPTIONS_TEXT
    assert "# ASSUMPTIONS" not in run_l1.SYSTEM                       # the main families keep version 1's instruction
    src = (ROOT / "llm_pipeline/stage2_codegen/run_l1.py").read_text()
    assert '"STAGE2_SOURCE": "ledger" if args.source == "assumptions"' in src
    import json
    s = json.loads((ROOT / "data/stage2_l1/schema.json").read_text())
    assert "category" in s["panel.parquet"]["type_notes"]["cusip"]
    assert "Int64" in s["panel.parquet"]["type_notes"]["fce_val"]


def test_prepilot_review_fixes_25_oct():
    """The data-contract notes (data/_build/review_prepilot_2026-10-25.md: M1, M7, M9, L2, L6) and every date32 column noted."""
    import json
    src = (ROOT / "llm_pipeline/stage2_codegen/run_l1.py").read_text()
    assert '"source": key[1]' in src and '"system_sha256"' in src
    assert "splitlines()[-60:]" in (ROOT / "llm_pipeline/stage2_codegen/grader_l1.py").read_text()
    assert g.feedback({"outcome": "crashed", "check": "execution", "message": "x"}).endswith(g.FEEDBACK_FLAG)   # tests/test_feedback_2026_10_28.py
    for f in ("data/stage2_l1/schema.json",):
        s = json.loads((ROOT / f).read_text())
        for fn, v in s.items():
            for c, t in (v.get("columns") or {}).items() if isinstance(v.get("columns"), dict) else []:
                if str(t).startswith("date32"):
                    assert "Python date objects" in v.get("type_notes", {}).get(c, ""), (fn, c)
    s = _server("L1")
    try:
        r = s.get_data_contract("Spread", s.server_info()["oracle"])
        assert "served as an input" in r["error"]
    finally:
        os.environ.pop("STAGE2_TASK", None)
        _server("levels")
