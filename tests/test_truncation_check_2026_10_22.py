"""The truncation check's parts that need no Docker. Cutting removes every row dated after the cut and
keeps the rest (parquet by its date column, the Fama-French and VIX CSV files by their own date formats); the comparison up to the
cut finds a look-ahead module's changed earlier values and finds nothing for a causal one; every input file of both oracles' L1
contracts has a cut rule."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import truncation_check as tc  # noqa: E402
from llm_pipeline.stage2_codegen.contract import contract_for  # noqa: E402


def test_every_input_file_has_a_cut_rule():
    for o in ("oracle_1", "oracle_2"):
        for _n, _f, _c, files in contract_for(o).values():
            for f in files:
                assert f.endswith(".csv") or f in tc.DATECOL or f in tc.UNDATED, (o, f)


def test_cut_parquet_and_csv(tmp_path, monkeypatch):
    src = tmp_path / "in"
    src.mkdir()
    monkeypatch.setattr(tc.grader_l1, "IN", src)
    monkeypatch.setattr(tc, "TRUNC", tmp_path / "tr")
    pd.DataFrame({"cusip": "x", "date": pd.date_range("2012-10-31", periods=5, freq="ME"), "v": range(5)}).to_parquet(src / "panel.parquet")
    (src / "ff_factors.csv").write_text("note line\n\n,Mkt-RF,SMB\n201211, 1.0, 2.0\n201301, 3.0, 4.0\n\n Annual Factors\n,Mkt-RF\n  2012,  5.0\n  2013,  6.0\n")
    (src / "vix_history.csv").write_text("DATE,OPEN\n12/31/2012,1\n01/02/2013,2\n")
    d = tc.truncated_inputs(["panel.parquet", "ff_factors.csv", "vix_history.csv"], "2012-12-31")
    p = pd.read_parquet(d / "panel.parquet")
    assert list(p["v"]) == [0, 1, 2]
    ff = (d / "ff_factors.csv").read_text()
    assert "201211" in ff and "201301" not in ff and "  2012," in ff and "  2013," not in ff and "note line" in ff
    vix = (d / "vix_history.csv").read_text()
    assert "12/31/2012" in vix and "01/02/2013" not in vix


def test_compare_upto_finds_lookahead_only(tmp_path):
    d = pd.date_range("2012-01-31", periods=24, freq="ME")
    full = pd.DataFrame({"cusip": "A", "date": d, "value": np.arange(24.0)})
    full.to_parquet(tmp_path / "full.parquet")
    causal = full[full["date"] <= "2012-12-31"]
    causal.to_parquet(tmp_path / "causal.parquet")
    assert tc.compare_upto(tmp_path / "full.parquet", tmp_path / "causal.parquet", "2012-12-31")["differ_up_to_cut"] == 0
    look = causal.assign(value=causal["value"] + (causal["date"] >= "2012-06-30") * 0.5)   # earlier values change with the cut
    look.to_parquet(tmp_path / "look.parquet")
    r = tc.compare_upto(tmp_path / "full.parquet", tmp_path / "look.parquet", "2012-12-31")
    assert r["differ_up_to_cut"] == 7 and r["first_months_differing"][0] == "2012-06"


def test_l4_selection_picks_failed_runs_only(tmp_path, monkeypatch):
    """LOOKAHEAD (b) at L4: failed, not crashed runs are checked; --validate takes the passing ones."""
    import json
    monkeypatch.setattr(tc, "RESULTS", tmp_path)
    for run, outcome in ((1, "equivalent"), (2, "ran_but_wrong"), (3, "crashed")):
        a = tmp_path / "l4" / "m" / "oracle_1" / "ledger" / f"run{run}" / "attempt0"
        (a / "output").mkdir(parents=True)
        (a / "output" / "monthly.csv").write_text("month\n")
        (a / "grade.json").write_text(json.dumps({"outcome": outcome, "share_within_tolerance": 0.5}))
    assert [p.parent.name for p in tc.select_l4("m", "oracle_1", "ledger", False)] == ["run2"]
    assert [p.parent.name for p in tc.select_l4("m", "oracle_1", "ledger", True)] == ["run1"]
