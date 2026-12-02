"""
Unit tests for three features of reference_pipeline/pipeline.py, all on
small synthetic frames (no data files are read).

  Cost base on dollar positions. The dollar-position net figures charge 18.9 bp
     on the dollar positions w / scale_den, as KPP's code does
     (JF2_turnover_calcs.m lines 17 to 27 and 43 to 48). The net Sharpe divides
     by the std of the GROSS return and the legs are KPP's percentile legs
     (tests/test_pipeline_align_kpp_2026_10_06.py).
  Rank diagnostic switch. --rank-all-available ranks each
     characteristic over every bond that has it in the month, before the
     complete-case rule, as KPP's paper build does.
  Microstructure comparison run. --microstructure
     unadjusted_bgn pairs OSBAP's unadjusted price-based signals with
     month-begin returns.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))

import pipeline as P  # noqa: E402
from pipeline import (  # noqa: E402
    TC_ONE_WAY,
    book_turnovers,
    dollar_positions,
    ls_weights,
    monthly_series,
    run_gamma,
)


# ---------------------------------------------------------------- G helpers
def _synthetic_oos(n_months: int = 8, n_bonds: int = 25, seed: int = 0) -> pd.DataFrame:
    """A panel whose cross-section changes every month (bonds enter and leave)
    and whose scale_den differs by bond and month."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2006-08-31", periods=n_months, freq="ME")
    rows = []
    for d in dates:
        present = [i for i in range(n_bonds + 5) if rng.random() < 0.85]
        for i in present:
            rows.append({"date": d, "cusip": f"C{i:02d}",
                         "expected": float(rng.normal()),
                         "actual": float(rng.normal(0.01, 0.05)),
                         "scale_den": float(max(0.25, rng.uniform(0.1, 2.0)))})
    oos = pd.DataFrame(rows)
    oos["month"] = oos["date"].dt.to_period("M")
    return oos


def _ls(oos: pd.DataFrame) -> pd.Series:
    return oos.groupby("month").apply(P.ls_return, include_groups=False)


def _gamma_inputs(oos):
    months = list(_ls(oos).index)
    raw_w = {m: ls_weights(oos[oos["month"] == m]) for m in months}
    real = {m: oos[oos["month"] == m].set_index("cusip")["actual"] for m in months}
    den = {m: oos[oos["month"] == m].set_index("cusip")["scale_den"] for m in months}
    return months, raw_w, real, den


# ---------------------------------------------------------------- G tests
def test_gamma_liquidate_closes_the_carried_position():
    """Two months, gamma 0.5. Month 1 holds A long (+1) and B short (-1), each with scale_den 0.5. In month 2
    B has left the cross-section and C is short; A's scale_den is now 0.25, C's 1.0. B is closed in month 2, so
    the dollar turnover is |4-2| + |0+2| + |-0.5| = 4.5."""
    m1, m2 = pd.Period("2006-08", "M"), pd.Period("2006-09", "M")
    raw_w = {m1: pd.Series({"A": 1.0, "B": -1.0}), m2: pd.Series({"A": 1.0, "C": -1.0})}
    real = {m1: pd.Series({"A": 0.02, "B": 0.01}), m2: pd.Series({"A": 0.03, "C": 0.0})}
    den = {m1: pd.Series({"A": 0.5, "B": 0.5}), m2: pd.Series({"A": 0.25, "C": 1.0})}
    r = run_gamma([m1, m2], raw_w, real, den, 0.5)
    assert np.isclose(r["turnover_raw"], 4.5)


def test_dollar_positions_and_book_turnovers_by_hand():
    """Tangency book: weights on scaled bonds become dollar positions w / den.
    Month 1: X 0.5 (den 0.25), Y -0.5 (den 0.5) -> X 2.0, Y -1.0.
    Month 2: X 0.5 (den 0.5), Z -0.5 (den 0.25) -> X 1.0, Z -2.0.
    Dollar turnover: |1-2| + |0+1| + |-2| = 4.0; normalised by the previous
    gross position 3.0 -> 4/3. On the scaled weights: |0| + 0.5 + 0.5 = 1.0,
    normalised 1.0 / 1.0."""
    w1 = pd.Series({"X": 0.5, "Y": -0.5})
    w2 = pd.Series({"X": 0.5, "Z": -0.5})
    d1 = pd.Series({"X": 0.25, "Y": 0.5, "Q": 9.0})     # Q not held: ignored
    d2 = pd.Series({"X": 0.5, "Z": 0.25})
    p1, p2 = dollar_positions(w1, d1), dollar_positions(w2, d2)
    assert np.allclose(p1.to_numpy(), [2.0, -1.0]) and np.allclose(p2.to_numpy(), [1.0, -2.0])
    raw_d, norm_d = book_turnovers([p1, p2])
    assert np.allclose(raw_d, [4.0]) and np.allclose(norm_d, [4.0 / 3.0])
    raw_s, norm_s = book_turnovers([w1, w2])
    assert np.allclose(raw_s, [1.0]) and np.allclose(norm_s, [1.0])
    with pytest.raises(ValueError):
        dollar_positions(w1, pd.Series({"X": 0.25}))      # Y has no scale_den


def test_monthly_series_writes_headline_aliases_and_comparisons():
    oos = _synthetic_oos(n_months=3, n_bonds=10)
    ls = _ls(oos)
    net = [0.01, 0.02, 0.03]
    turn = [8.0, 2.0, 1.0]
    tan_dates = list(pd.to_datetime(sorted(oos["date"].unique())))
    ms = monthly_series(oos, ls, net, turn, tan_dates, [0.1, 0.2, 0.3], [0.1, 0.2, 0.3],
                        net_rets_scaled=[0.011, 0.021, 0.031], turnovers_scaled=[2.0, 0.5, 0.25],
                        turnovers_kpp=[np.nan, 0.5, 0.25],
                        tan_net=[0.19, 0.29], tan_net_scaled=[0.195, 0.295])
    assert np.allclose(ms["ls_net_19bp"], net)
    assert np.allclose(ms["ls_net_19bp_bond_cost"], net)            # alias
    assert np.allclose(ms["ls_turnover_raw"], turn)
    assert np.allclose(ms["ls_turnover_raw_bond"], turn)            # alias
    assert np.allclose(ms["ls_net_19bp_scaled_weights"], [0.011, 0.021, 0.031])
    assert np.isnan(ms["ls_turnover_kpp"].iloc[0])
    # the tangency net series start one month after the gross series
    assert np.isnan(ms["tangency_net_19bp"].iloc[0])
    assert np.allclose(ms["tangency_net_19bp"].iloc[1:], [0.19, 0.29])
    assert np.allclose(ms["tangency_net_19bp_scaled_weights"].iloc[1:], [0.195, 0.295])


# ---------------------------------------------------------------- H tests
def test_rank_within_month_equals_the_per_month_formula():
    """rank_scale_within_month must give exactly what Stage 3's
    groupby(date).transform(cross_sectional_rank_scale) gives, ties and missing
    values included."""
    from reference_pipeline.utils import cross_sectional_rank_scale, rank_scale_within_month
    rng = np.random.default_rng(1)
    n = 300
    d = pd.DataFrame({"date": rng.choice(pd.date_range("2006-01-31", periods=4, freq="ME"), n),
                      "x": rng.integers(0, 20, n).astype(float)})        # many ties
    d.loc[rng.random(n) < 0.2, "x"] = np.nan
    a = rank_scale_within_month(d["x"], d["date"])
    b = d.groupby("date")["x"].transform(cross_sectional_rank_scale)
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)
    assert a.isna().equals(d["x"].isna())


def test_rank_within_month_screens_by_hand():
    """One month, OAS (decimals) 0.001, 0.010, 0.020, 0.030, 0.300 and one
    missing. With the 50 to 2,000 bp screens, 0.001 and 0.300 are set to missing
    BEFORE ranking, so the remaining three get ranks 1, 2, 3, max 3, and KPP's
    (rank - 1) / (max - 1) - 0.5 gives -0.5, 0.0, +0.5. Without the
    screens the same three would be ranks 2, 3, 4 of max 5: -0.25, 0.0, +0.25."""
    from reference_pipeline.utils import rank_scale_within_month
    x = pd.Series([0.001, 0.010, 0.020, 0.030, 0.300, np.nan])
    dates = pd.Series([pd.Timestamp("2010-01-31")] * 6)
    r = rank_scale_within_month(x, dates, 0.005, 0.20)
    assert np.isnan(r.iloc[0]) and np.isnan(r.iloc[4]) and np.isnan(r.iloc[5])
    assert np.allclose(r.iloc[1:4].to_numpy(), [-0.5, 0.0, 0.5])
    r0 = rank_scale_within_month(x, dates)
    assert np.allclose(r0.iloc[1:4].to_numpy(), [-0.25, 0.0, 0.25])
    # duration screen: only a lower bound
    dur = pd.Series([0.1, 0.25, 3.0])
    rd = rank_scale_within_month(dur, dates.iloc[:3], 0.25, None)
    assert np.isnan(rd.iloc[0]) and np.allclose(rd.iloc[1:].to_numpy(), [-0.5, 0.5])


def test_rank_all_available_differs_from_complete_case_ranking():
    """The point of the switch: a bond missing ANOTHER characteristic still
    counts in this characteristic's ranking. Four bonds, x = 1, 2, 3, 4; bond 3
    lacks y. With KPP's (rank - 1) / (max - 1) - 0.5: ranked over all
    available, bond 2 sits at 1/3 - 0.5 = -1/6; ranked within the complete cases
    (bonds 1, 2, 4) it sits at 1/2 - 0.5 = 0."""
    from reference_pipeline.utils import cross_sectional_rank_scale, rank_scale_within_month
    d = pd.DataFrame({"date": [pd.Timestamp("2010-01-31")] * 4,
                      "x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 1.0, np.nan, 1.0]})
    allav = rank_scale_within_month(d["x"], d["date"])
    cc = d.dropna(subset=["x", "y"])
    within = cc.groupby("date")["x"].transform(cross_sectional_rank_scale)
    assert np.isclose(allav.iloc[1], 1 / 3 - 0.5) and np.isclose(within.iloc[1], 0.0)


def test_rank_all_available_flag_and_suffix_are_wired():
    src = (ROOT / "reference_pipeline" / "pipeline.py").read_text(encoding="utf-8")
    assert '"--rank-all-available"' in src
    assert '("_rankall" if rank_all_available else "")' in src
    assert "rank_all_available=args.rank_all_available" in src


# ---------------------------------------------------------------- I tests
def _tiny_panel():
    """Two bonds. A has seven months (so its last month has a t-6 value); B has
    one month with the unadjusted signal missing, and one with md_dur zero."""
    dates = list(pd.date_range("2010-01-31", periods=7, freq="ME"))
    rows = []
    for k, d in enumerate(dates):
        rows.append({"cusip": "A", "date": d, "oas": 0.010 + 0.001 * k, "spread_dur": 5.0,
                     "cs": 0.012 + 0.001 * k, "md_dur": 5.0, "ret_vw": 0.01, "ret_vw_bgn": 0.008,
                     "d2d": 3.0, "mom6_spread": np.nan, "spread_to_d2d": np.nan, "tret": 0.0})
    rows.append({"cusip": "B", "date": dates[0], "oas": 0.02, "spread_dur": 4.0, "cs": 0.02,
                 "md_dur": 4.0, "ret_vw": 0.02, "ret_vw_bgn": np.nan, "d2d": 2.0,
                 "mom6_spread": np.nan, "spread_to_d2d": np.nan, "tret": 0.0})
    rows.append({"cusip": "B", "date": dates[1], "oas": 0.02, "spread_dur": 4.0, "cs": 0.02,
                 "md_dur": 0.0, "ret_vw": 0.02, "ret_vw_bgn": 0.019, "d2d": 2.0,
                 "mom6_spread": np.nan, "spread_to_d2d": np.nan, "tret": 0.0})
    df = pd.DataFrame(rows)
    df["cusip"] = df["cusip"].astype("string")
    mmn = pd.DataFrame({
        "cusip": ["A"] * 7 + ["B"],
        "date": dates + [dates[1]],
        "cs_mmn": [0.012 + 0.001 * k + 0.002 for k in range(7)] + [0.025],
        "md_dur_mmn": [5.5] * 7 + [4.2],
    })                    # B's first month is absent from mmn
    return df, mmn


def test_unadjusted_substitution_by_hand():
    df, mmn = _tiny_panel()
    out = P.substitute_unadjusted_microstructure(df.copy(), mmn)
    a = out[out["cusip"] == "A"].reset_index(drop=True)
    # oas_unadj = oas + (cs_mmn - cs) = oas + 0.002; spread_dur x 5.5 / 5.0 = 5.5
    assert np.allclose(a["oas"], [0.012 + 0.001 * k for k in range(7)])
    assert np.allclose(a["spread_dur"], 5.5)
    assert np.allclose(a["cs"], [0.014 + 0.001 * k for k in range(7)]) and np.allclose(a["md_dur"], 5.5)
    assert np.allclose(a["ret_vw"], 0.008)                 # month-begin return
    assert np.allclose(a["tret"], 0.0)                     # the hedge is unchanged
    # mom6_spread on A's seventh month: ln(0.012) - ln(0.018); undefined before it
    assert np.isnan(a["mom6_spread"].iloc[:6]).all()
    assert np.isclose(a["mom6_spread"].iloc[6], np.log(0.012) - np.log(0.018))
    # spread_to_d2d = sign(oas) x logaddexp(0, ln oas - ln N(-DD))
    from scipy.stats import norm
    exp = np.logaddexp(0.0, np.log(0.012) - norm.logcdf(-3.0))
    assert np.isclose(a["spread_to_d2d"].iloc[0], exp)
    b = out[out["cusip"] == "B"].reset_index(drop=True)
    # B month 1: no mmn row, so no unadjusted oas or duration, and no month-begin return
    assert np.isnan(b.loc[0, "oas"]) and np.isnan(b.loc[0, "spread_dur"]) and np.isnan(b.loc[0, "ret_vw"])
    # B month 2: oas 0.02 + (0.025 - 0.02) = 0.025; md_dur zero, so duration missing
    assert np.isclose(b.loc[1, "oas"], 0.025) and np.isnan(b.loc[1, "spread_dur"])


def test_unadjusted_substitution_happens_before_the_lag():
    """After the calendar lag, row t must carry the UNADJUSTED value of month
    t-1: the substitution is keyed by calendar month and runs first."""
    df, mmn = _tiny_panel()
    out = P.substitute_unadjusted_microstructure(df.copy(), mmn)
    lagged = P.lag_by_calendar(out.copy(), {"oas": 1, "spread_dur": 1})
    a = lagged[lagged["cusip"] == "A"].sort_values("date").reset_index(drop=True)
    assert np.isnan(a.loc[0, "oas"])
    assert np.allclose(a.loc[1:, "oas"].to_numpy(), [0.012 + 0.001 * k for k in range(6)])


def test_derived_spread_chars_match_the_builder_formulas():
    """derived_spread_chars on the ADJUSTED oas must reproduce the builder's
    recipe, here recomputed by hand: floor at 1 bp before the log, a keyed
    six-month merge, and the signed log of OAS / N(-DD)."""
    from scipy.stats import norm
    dates = list(pd.date_range("2010-01-31", periods=8, freq="ME"))
    oas = [0.00005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, -0.001]
    df = pd.DataFrame({"cusip": ["A"] * 8, "date": dates, "oas": oas, "d2d": [1.0] * 8})
    df = df.drop(index=2).reset_index(drop=True)       # a gap: month 3 missing
    m6, s2d = P.derived_spread_chars(df)
    fl = np.log(np.maximum(np.array(df["oas"]), 1e-4))
    # row for 2010-07 (index 5 after the drop) pairs with 2010-01: ln(1bp) - ln(0.06)
    assert np.isclose(m6[5], np.log(1e-4) - np.log(0.06))
    # row for 2010-08 pairs with 2010-02: ln(0.01) - ln(1bp)
    assert np.isclose(m6[6], np.log(0.01) - fl[6])
    assert np.isnan(m6[:5]).all()
    exp = np.sign(df["oas"]) * np.logaddexp(0.0, np.log(np.abs(df["oas"])) - norm.logcdf(-1.0))
    assert np.allclose(s2d, exp.to_numpy())


def test_microstructure_flag_and_suffix_are_wired():
    src = (ROOT / "reference_pipeline" / "pipeline.py").read_text(encoding="utf-8")
    # three modes; unadjusted_end is tested in tests/test_pipeline_diagnostics_2026_10_06.py
    assert '"--microstructure"' in src and 'MICROSTRUCTURE = ("adjusted", "unadjusted_bgn", ' in src
    assert '("_mmnbgn" if microstructure == "unadjusted_bgn" else "")' in src
    # The base-panel read also loads ret_vw_bgn for --return-price bgn, so the condition is
    # (microstructure == "unadjusted_bgn" or return_price == "bgn").
    assert '(["ret_vw_bgn"] if (microstructure == "unadjusted_bgn"' in src
