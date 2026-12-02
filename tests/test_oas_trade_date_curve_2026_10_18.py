"""build_oas.py solves each bond's OAS on the Liu-Wu
curve of its own end-trade date dt_e. These tests check, on real bond-months of one month of the panel (non-US, the smaller
set, so the test stays fast):
  1. the curve date is the LAST curve observation on or before dt_e, inside the bond's month (else the month's last date);
  2. solve_month_trade gives every bond exactly the OAS, spread duration and z-spread of pricing that bond ALONE on its
     own date's curve (so the grouping cannot hand a bond another day's curve);
  3. bonds whose curve date is the month's last curve date get the same OAS as the month-end build, and at least one
     bond with an earlier curve date gets a different one (so the test can tell the two builds apart);
  4. the build's default uses the adjusted yield's signal date.
The other tests cover the explicit trade-date mode."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))


@pytest.fixture(scope="module")
def month():
    import os
    import build_oas as bo
    if not (ROOT / "data/main_panel_2025.parquet").exists() or not (ROOT / "data/liu_wu_yields.parquet").exists():
        pytest.skip("panel or Liu-Wu curve not on disk")
    cwd = os.getcwd(); os.chdir(ROOT)
    try:
        p, curve, ccols = bo.load_universe("nonUSA")
        p["curve_date"], daily, _ = bo.trade_date_curves(p, ccols)
    finally:
        os.chdir(cwd)
    mo = pd.Timestamp("2015-06-30")
    d = p[p["date"] == mo]
    # keep the test small: up to 40 bonds, spread over every curve date of the month
    d = d.groupby("curve_date").head(8).copy()
    return bo, d, mo, daily, curve, ccols


def test_default_is_the_adjusted_signal_date():
    import build_oas as bo
    assert bo.CURVE_DATE == "signal"
    src = (ROOT / "reference_pipeline/build_oas.py").read_text()
    assert 'ap.add_argument("--curve-date", choices=["signal", "trade", "month_end"], default=CURVE_DATE,' in src


def test_curve_date_is_the_last_on_or_before_the_trade(month):
    bo, d, mo, daily, curve, ccols = month
    dates = daily.index.to_numpy()
    for _, r in d.iterrows():
        cd = np.datetime64(r["curve_date"])
        assert pd.Timestamp(cd).to_period("M") == mo.to_period("M")
        if pd.notna(r["dt_e"]) and pd.Timestamp(r["dt_e"]).to_period("M") == mo.to_period("M"):
            de = np.datetime64(pd.Timestamp(r["dt_e"]))
            assert cd <= de
            later = dates[(dates > cd) & (dates <= de)]
            assert len(later) == 0, f"{r['cusip']}: a later curve date {later[0]} is on or before dt_e {de}"
    assert d["curve_date"].nunique() >= 2, "the test month should hold more than one curve date"


def test_each_bond_gets_its_own_dates_curve(month):
    bo, d, mo, daily, curve, ccols = month
    got = bo.solve_month_trade(d, mo, daily).set_index("cusip")
    for _, r in d.iterrows():
        one = bo.solve_month(d[d["cusip"] == r["cusip"]], mo, daily.loc[r["curve_date"]].to_numpy(float)).iloc[0]
        g = got.loc[r["cusip"]]
        assert pd.Timestamp(g["curve_date"]) == pd.Timestamp(r["curve_date"])
        for c in ("oas", "spread_dur", "z_spread"):
            assert abs(float(g[c]) - float(one[c])) <= 1e-7, f"{r['cusip']} {c}: grouped {g[c]} alone {one[c]}"


def test_month_end_bonds_unchanged_and_earlier_bonds_differ(month):
    bo, d, mo, daily, curve, ccols = month
    got = bo.solve_month_trade(d, mo, daily).set_index("cusip")
    old = bo.solve_month(d, mo, curve.loc[mo.to_period("M"), ccols].to_numpy(float)).set_index("cusip")
    last = pd.Timestamp(daily.index[daily.index.to_period("M") == mo.to_period("M")].max())
    at_end = d.loc[pd.to_datetime(d["curve_date"]) == last, "cusip"]
    before = d.loc[pd.to_datetime(d["curve_date"]) < last, "cusip"]
    assert len(at_end) and len(before)
    for c in at_end:
        assert abs(got.loc[c, "oas"] - old.loc[c, "oas"]) <= 1e-9
    diff = (got.loc[before, "oas"] - old.loc[before, "oas"]).abs()
    assert (diff > 1e-7).any(), "no bond with an earlier curve date changed: the trade-date curve is not used"
