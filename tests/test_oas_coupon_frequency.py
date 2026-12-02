"""
Coupon frequency in the OAS engine.

build_oas.py prices each bond at its own FISD interest_frequency (1, 2, 4 or
12 coupons a year), not every bond as a semi-annual payer.
These tests check:
  1. the code map: documented counts pass through, every other code is priced
     semi-annual;
  2. a hand-computed case: a 2-year 6 per cent bullet priced at par, quarterly
     against semi-annual, on a flat 4 per cent curve;
  3. a callable quarterly payer and a callable monthly payer run on their own
     lattices and behave like callables;
  4. --refresh-frequency replaces only the rows of bonds that do not pay
     semi-annually;
  5. (integration) on real bonds, a semi-annual payer's results are
     bit-for-bit those of a semi-annual solve.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import build_oas as bo  # noqa: E402
import oas_engine as oe  # noqa: E402

FLAT = np.full(360, 4.0)          # flat 4 per cent continuously compounded zero curve
MO = pd.Timestamp("2010-06-30")


def _bonds(**cols) -> pd.DataFrame:
    """A synthetic month of bonds with the columns solve_month reads."""
    n = len(cols["freq"])
    base = {"cusip": [f"B{i}" for i in range(n)], "date": [MO] * n,
            "coupon": [6.0] * n, "tmat": [2.0] * n, "ytm": [0.06] * n,
            "use_call": [False] * n, "yrs_to_call": [np.nan] * n,
            "call_freq": ["none"] * n}
    base.update(cols)
    return pd.DataFrame(base)


def test_coupon_freq_maps_only_documented_codes():
    codes = pd.Series(["1", "2", "4", "12", "12.0", " 4 ", "0", "99", "13",
                       "14", "15", "16", "-1", None])
    got = bo.coupon_freq(codes).tolist()
    assert got == [1, 2, 4, 12, 12, 4, 2, 2, 2, 2, 2, 2, 2, 2]


def test_two_year_six_percent_bullet_quarterly_against_semi_annual_by_hand():
    """A bond whose yield equals its coupon, compounded at its own frequency f,
    is priced at par. Discounting at that yield is the same as discounting at
    the continuous rate f*ln(1 + 0.06/f), so on a flat 4 per cent curve the
    spread is f*ln(1 + 0.06/f) - 0.04, and the spread duration is the
    weighted average time of the cash flows at that rate."""
    # cash flows: semi-annual 4 coupons of 3.00, quarterly 8 coupons of 1.50
    t2, c2 = oe.cashflows(6.0, 2.0, freq=2)
    t4, c4 = oe.cashflows(6.0, 2.0, freq=4)
    assert np.allclose(t2, [0.5, 1.0, 1.5, 2.0]) and np.allclose(c2, [3, 3, 3, 103])
    assert np.allclose(t4, np.arange(1, 9) / 4) and np.allclose(c4, [1.5] * 7 + [101.5])
    # price from the 6 per cent yield at the bond's own frequency is par
    assert abs(oe.price_from_ytm(t2, c2, 0.06, freq=2) - 100.0) < 1e-10
    assert abs(oe.price_from_ytm(t4, c4, 0.06, freq=4) - 100.0) < 1e-10

    # hand values
    s_semi = 2 * math.log(1.03) - 0.04          # 0.0191176 = 191.18 bp
    s_qtr = 4 * math.log(1.015) - 0.04          # 0.0195537 = 195.54 bp
    d_semi = sum(t * c * 1.03 ** (-2 * t) for t, c in zip(t2, c2)) / 100.0
    d_qtr = sum(t * c * 1.015 ** (-4 * t) for t, c in zip(t4, c4)) / 100.0
    assert abs(1e4 * s_semi - 191.18) < 0.01 and abs(1e4 * s_qtr - 195.54) < 0.01
    assert abs(d_semi - 1.91431) < 1e-5 and abs(d_qtr - 1.89955) < 1e-5

    res = bo.solve_month(_bonds(freq=[2, 4]), MO, FLAT)
    assert abs(res["oas"].iloc[0] - s_semi) < 1e-8
    assert abs(res["oas"].iloc[1] - s_qtr) < 1e-8
    assert np.allclose(res["z_spread"], res["oas"], atol=0)          # no call
    assert abs(res["spread_dur"].iloc[0] - d_semi) < 1e-5
    assert abs(res["spread_dur"].iloc[1] - d_qtr) < 1e-5
    # n_steps counts steps of the bond's own lattice: 4 half-years, 8 quarters
    assert res["n_steps"].tolist() == [4, 8]


def test_callable_quarterly_and_monthly_payers_run_on_their_own_lattice():
    d = _bonds(freq=[4, 4, 12, 4], tmat=[5.0] * 4, coupon=[7.0] * 4, ytm=[0.07] * 4,
               use_call=[True, True, True, False], yrs_to_call=[1.0] * 4,
               call_freq=["cont", "semi", "cont", "none"])
    res = bo.solve_month(d, MO, FLAT)
    assert np.isfinite(res[["oas", "spread_dur", "z_spread"]].to_numpy()).all()
    call = res.iloc[:3]
    bullet = res.iloc[3]
    assert (call["oas"] < call["z_spread"]).all()        # a call has positive value
    assert (call["spread_dur"] < bullet["spread_dur"]).all()   # and shortens duration
    # callable every quarter is worth at least as much as callable twice a year
    assert call["call_value_bp"].iloc[0] >= call["call_value_bp"].iloc[1] - 1e-9
    assert res["n_steps"].tolist() == [20, 20, 60, 20]


def test_refresh_month_replaces_only_bonds_that_do_not_pay_semi_annually(tmp_path):
    d = _bonds(freq=[2, 4, 12, 1, 2], tmat=[2.0, 3.0, 4.0, 5.0, 6.0])
    full = bo.solve_month(d, MO, FLAT)
    stored = full.copy()
    stored["oas"] = -1.0                                   # mark every stored row
    f = tmp_path / "201006.parquet"
    stored.to_parquet(f, index=False)
    new, n = bo.refresh_month(d, MO, FLAT, f)
    assert n == 3
    semi = (d["freq"] == 2).to_numpy()
    assert (new.loc[semi, "oas"] == -1.0).all()            # semi rows kept as stored
    cols = ["oas", "spread_dur", "z_spread", "call_value_bp", "callable", "n_steps"]
    pd.testing.assert_frame_equal(new.loc[~semi, cols], full.loc[~semi, cols],
                                  check_exact=True)        # same as a full solve
    # a shard that no longer matches the universe is refused
    stored.iloc[::-1].to_parquet(f, index=False)
    with pytest.raises(SystemExit):
        bo.refresh_month(d, MO, FLAT, f)


@pytest.mark.integration
def test_semi_annual_payers_are_bit_for_bit_unchanged_on_real_bonds():
    """Prices real bonds from two months with the code before the change
    (backup in data/_build/) and with the current code; every semi-annual
    payer, callable or not, must give identical numbers."""
    bak = ROOT / "data" / "_build" / "build_oas_before_2026-10-05_freq.py.bak"
    if not bak.exists() or not (ROOT / "data" / "main_panel_2025.parquet").exists():
        pytest.skip("backup of the old build_oas.py or the panel not on disk")
    loader = importlib.machinery.SourceFileLoader("build_oas_old", str(bak))
    spec = importlib.util.spec_from_loader("build_oas_old", loader)
    old = importlib.util.module_from_spec(spec)
    loader.exec_module(old)
    import os
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        p, curve, ccols = bo.load_universe("USA")
    finally:
        os.chdir(cwd)
    rng = np.random.default_rng(0)
    for ym in ("2004-03", "2016-11"):
        mo = pd.Timestamp(ym) + pd.offsets.MonthEnd(0)
        d = p[p["date"] == mo]
        # a sample with every frequency and the callables
        pick = np.concatenate([
            rng.choice(np.flatnonzero((d["freq"] == 2) & ~d["use_call"]), 150, replace=False),
            np.flatnonzero((d["freq"] == 2) & d["use_call"])[:150],
            np.flatnonzero(d["freq"] != 2)[:60]])
        s = d.iloc[np.sort(pick)]
        cv = curve.loc[pd.Period(mo, freq="M"), ccols].to_numpy(float)
        a, b = old.solve_month(s, mo, cv), bo.solve_month(s, mo, cv)
        semi = (s["freq"] == 2).to_numpy()
        assert semi.sum() >= 250 and (~semi).sum() > 0
        pd.testing.assert_frame_equal(a.loc[semi].reset_index(drop=True),
                                      b.loc[semi].reset_index(drop=True), check_exact=True)
