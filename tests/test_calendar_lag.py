"""
The signal lag must be by CALENDAR month, keyed on (cusip, date), never
positional (Stage 1b of pipeline.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference_pipeline"))   # pipeline imports kpp_metrics bare

from reference_pipeline.pipeline import lag_by_calendar  # noqa: E402


def _panel():
    # bond A: Jan, Feb, Mar, then a gap, then Jun.  bond B: Jan, Feb.
    rows = [
        ("A", "2010-01-31", 1.0, 10.0), ("A", "2010-02-28", 2.0, 20.0),
        ("A", "2010-03-31", 3.0, 30.0), ("A", "2010-06-30", 6.0, 60.0),
        ("B", "2010-01-31", 7.0, 70.0), ("B", "2010-02-28", 8.0, 80.0),
    ]
    df = pd.DataFrame(rows, columns=["cusip", "date", "x", "keep"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_lag_takes_the_previous_calendar_month():
    out = lag_by_calendar(_panel(), {"x": 1, "keep": 0})
    a = out[out.cusip == "A"].set_index("date")["x"]
    assert np.isnan(a["2010-01-31"])          # nothing before January
    assert a["2010-02-28"] == 1.0
    assert a["2010-03-31"] == 2.0


def test_row_after_a_gap_gets_nan_not_the_stale_value():
    out = lag_by_calendar(_panel(), {"x": 1})
    a = out[out.cusip == "A"].set_index("date")["x"]
    # a positional shift would have put March's 3.0 here; May does not exist
    assert np.isnan(a["2010-06-30"])


def test_no_leak_across_bonds_and_unlagged_columns_untouched():
    out = lag_by_calendar(_panel(), {"x": 1, "keep": 0})
    b = out[out.cusip == "B"].set_index("date")
    assert np.isnan(b.loc["2010-01-31", "x"])   # not A's December, not anything
    assert b.loc["2010-02-28", "x"] == 7.0
    assert (out["keep"].to_numpy() == _panel()["keep"].to_numpy()).all()


def test_row_count_and_order_preserved():
    p = _panel().sample(frac=1.0, random_state=3).reset_index(drop=True)
    out = lag_by_calendar(p, {"x": 1})
    assert len(out) == len(p)
    assert (out["cusip"].to_numpy() == p["cusip"].to_numpy()).all()
    assert (out["date"].to_numpy() == p["date"].to_numpy()).all()


def test_two_month_lag_is_two_calendar_months():
    out = lag_by_calendar(_panel(), {"x": 2})
    a = out[out.cusip == "A"].set_index("date")["x"]
    assert a["2010-03-31"] == 1.0
    assert np.isnan(a["2010-02-28"])


def test_leap_year_february_and_every_month_end_of_2004_and_2010():
    """
    Is the right amount added in every month, including a
    29-day February? Build one bond with a value in every month-end of a leap
    year (2004) and a common year (2010) and require the lag to land on the
    previous calendar month every time: 29 Feb 2004 <- 31 Jan 2004,
    31 Mar 2004 <- 29 Feb 2004, 28 Feb 2010 <- 31 Jan 2010, and so on.
    """
    for year in (2004, 2010):
        dates = pd.date_range(f"{year}-01-31", f"{year}-12-31", freq="ME")
        assert len(dates) == 12 and dates[1].day == (29 if year == 2004 else 28)
        df = pd.DataFrame({"cusip": "L", "date": dates,
                           "x": np.arange(1, 13, dtype=float)})
        out = lag_by_calendar(df, {"x": 1}).set_index("date")["x"]
        assert np.isnan(out[dates[0]])
        for k in range(1, 12):
            assert out[dates[k]] == float(k), (
                f"{dates[k].date()} should carry {k} (the value of "
                f"{dates[k-1].date()}), got {out[dates[k]]}")
