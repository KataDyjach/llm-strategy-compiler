"""The annual two-presentation merge (the served Construction rule) takes each item first from the industrial row (cogs present), else the financial-services row (xt present), else the remaining
row, whatever the rows' dates; the record's date is the latest. The builder's coalesce_presentations() is the one place that
merges annual presentations; the quarterly merge of two rows with one datadate uses the same helper, presentation_rank(), with
the industrial row (cogsq present) first (one helper, one test for both places)."""
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import build_accounting_chars as b  # noqa: E402

NUM = ["cogs", "xt", "dlc", "revt"]


def _frame(rows):
    df = pd.DataFrame(rows, columns=["GVKEY", "fyear", "datadate", "curcd"] + NUM)
    df["datadate"] = pd.to_datetime(df["datadate"])
    return df


def _one(df):
    out = b.coalesce_presentations(df, NUM)
    assert len(out) == 1
    return out.iloc[0]


def test_industrial_row_wins_even_when_dated_earlier_or_later():
    # FS row first in file order and dated later; INDL row dated earlier: INDL's dlc and revt win, xt from FS
    r = _one(_frame([(1, 2001, "2002-03-31", "USD", np.nan, 5.0, 10.0, 100.0),
                     (1, 2001, "2001-12-31", "USD", 1.0, np.nan, 20.0, 200.0)]))
    assert (r["dlc"], r["revt"], r["xt"], r["cogs"]) == (20.0, 200.0, 5.0, 1.0)
    assert r["datadate"] == pd.Timestamp("2002-03-31")
    # the same with INDL dated later than FS (the old sort by date put FS first here)
    r = _one(_frame([(1, 2001, "2001-12-31", "USD", np.nan, 5.0, 10.0, 100.0),
                     (1, 2001, "2002-03-31", "USD", 1.0, np.nan, 20.0, 200.0)]))
    assert (r["dlc"], r["revt"]) == (20.0, 200.0)


def test_financial_services_row_before_remaining_row():
    # neither row (no cogs, no xt) dated earlier than the FS row: the FS value wins (served text: else FS, else remaining)
    r = _one(_frame([(2, 1999, "1999-06-30", "USD", np.nan, np.nan, 30.0, np.nan),
                     (2, 1999, "1999-12-31", "USD", np.nan, 7.0, 40.0, 400.0)]))
    assert (r["dlc"], r["revt"], r["xt"]) == (40.0, 400.0, 7.0)


def test_remaining_row_fills_what_the_others_lack_and_dates_order_within_presentation():
    # two INDL rows: the earlier datadate first; the remaining row supplies an item both INDL rows lack
    r = _one(_frame([(3, 2005, "2005-12-31", "USD", 1.0, np.nan, np.nan, 300.0),
                     (3, 2005, "2005-06-30", "USD", 2.0, np.nan, np.nan, 150.0),
                     (3, 2005, "2005-03-31", "USD", np.nan, np.nan, 9.0, np.nan)]))
    assert (r["cogs"], r["revt"], r["dlc"]) == (2.0, 150.0, 9.0)
    assert r["datadate"] == pd.Timestamp("2005-12-31")


def test_single_row_firm_years_unchanged_and_main_uses_the_function():
    df = _frame([(4, 2010, "2010-12-31", "CAD", 1.0, np.nan, 2.0, 3.0), (5, 2010, "2010-12-31", "USD", np.nan, np.nan, 4.0, 5.0)])
    out = b.coalesce_presentations(df, NUM).sort_values("GVKEY")
    assert out["dlc"].tolist() == [2.0, 4.0] and out["curcd"].tolist() == ["CAD", "USD"]
    assert "coalesce_presentations(a, num)" in inspect.getsource(b.main)
    src = inspect.getsource(b.coalesce_presentations)
    assert '["GVKEY", "fyear", "_fmt", "datadate", "_row"]' in src          # presentation before date
    assert 'presentation_rank(a, "cogs", "xt")' in src                       # FS (1) before the remaining row (2): the helper's order


def test_presentation_rank_orders_both_files_the_same_way():
    # annual: industrial 0, financial services 1, remaining 2; quarterly (no FS-only item): industrial 0, remaining 2
    a = pd.DataFrame({"cogs": [1.0, np.nan, np.nan], "xt": [np.nan, 5.0, np.nan]})
    assert b.presentation_rank(a, "cogs", "xt").tolist() == [0, 1, 2]
    q = pd.DataFrame({"cogsq": [np.nan, 2.0]})
    assert b.presentation_rank(q, "cogsq").tolist() == [2, 0]
    src = inspect.getsource(b.main)
    assert 'q["_fmt"] = presentation_rank(q, "cogsq")' in src and '["gvkey", "datadate", "_fmt", "_row"]' in src
    assert 'presentation_rank(a, "cogs", "xt")' in inspect.getsource(b.coalesce_presentations)


def test_quarterly_duplicate_takes_the_industrial_row_first():
    # the same merge as main(): sort by gvkey, datadate, presentation, file order; first non-missing of each item
    q = pd.DataFrame({"gvkey": [1.0, 1.0], "datadate": pd.to_datetime(["2010-03-31"] * 2),
                      "cogsq": [np.nan, 3.0], "revtq": [10.0, 20.0], "dlcq": [7.0, np.nan]})
    q["_fmt"] = b.presentation_rank(q, "cogsq"); q["_row"] = np.arange(len(q))
    out = (q.sort_values(["gvkey", "datadate", "_fmt", "_row"], kind="stable")
             .groupby(["gvkey", "datadate"], as_index=False).agg({c: "first" for c in ("cogsq", "revtq", "dlcq")}))
    assert (out.loc[0, "revtq"], out.loc[0, "cogsq"], out.loc[0, "dlcq"]) == (20.0, 3.0, 7.0)   # industrial wins; dlcq from the other row
