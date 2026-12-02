"""
Unit tests for four strategy statistics in reference_pipeline aligned to KPP's published code
(data/CorpBond_JF_public-1/). Small hand-computed cases; no data files are read.

  1. Net Sharpe = mean(net) / std(GROSS) x sqrt(12)   (JF2_turnover_calcs.m 43 to 48)
  2. Tangency weights scaled to 1 percent monthly volatility (tanptfnext.m;
     Table_4.m line 203)
  3. Quintile legs: signal <= 20th percentile and >= 80th percentile, MATLAB
     prctile (cssort_sp.m lines 25 to 30)
  4. tcost = 0.00189                                    (JF2_turnover_calcs.m line 2)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
sys.path.insert(0, str(ROOT))

import pipeline as P  # noqa: E402
from reference_pipeline.utils import (  # noqa: E402
    TANGENCY_TARGET_VOL_MONTHLY,
    TC_ONE_WAY,
    annualised_net_sharpe,
    annualised_sharpe,
    matlab_prctile,
    quintile_leg_masks,
    tangency_weights,
)


# ------------------------------------------------------- 1. net Sharpe
def test_net_sharpe_divides_by_the_gross_standard_deviation_by_hand():
    """net (0.01, 0.02, 0.03), gross (0.02, 0.03, 0.04): mean net 0.02, std of
    gross (ddof 1) 0.01, so 2.0 x sqrt(12) = 6.9282. The std of the net
    series is also 0.01 here, so a second case separates the two: gross
    (0.00, 0.03, 0.06) has std 0.03 and gives 0.02 / 0.03 x sqrt(12) = 2.3094."""
    net = np.array([0.01, 0.02, 0.03])
    assert annualised_net_sharpe(net, np.array([0.02, 0.03, 0.04])) == pytest.approx(2.0 * np.sqrt(12))
    assert annualised_net_sharpe(net, np.array([0.0, 0.03, 0.06])) == pytest.approx(
        (0.02 / 0.03) * np.sqrt(12))
    # std of the net return would give 6.9282 twice (sd divisor N - 1, ddof=1;
    # the gross Sharpe's default divisor is N: sharpe.m line 31)
    assert annualised_sharpe(net, ddof=1) == pytest.approx(2.0 * np.sqrt(12))


def test_net_sharpe_pairs_months_and_rejects_unequal_lengths():
    net = np.array([0.01, np.nan, 0.03, 0.02])
    gross = np.array([0.02, 0.05, np.nan, 0.03])
    # usable pairs: (0.01, 0.02) and (0.02, 0.03): mean net 0.015, std gross 0.00707
    expect = 0.015 / np.std([0.02, 0.03], ddof=1) * np.sqrt(12)
    assert annualised_net_sharpe(net, gross) == pytest.approx(expect)
    assert np.isnan(annualised_net_sharpe([0.01], [0.02]))
    with pytest.raises(ValueError):
        annualised_net_sharpe([0.01, 0.02], [0.01])


# ------------------------------------------------------- 2. tangency scale
def test_tangency_weights_hit_one_percent_monthly_volatility():
    mu = np.array([0.03, 0.01, -0.02, 0.005, 0.015])
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 5))
    sigma = A @ A.T / 100 + 1e-3 * np.eye(5)
    w = tangency_weights(mu, sigma)
    assert TANGENCY_TARGET_VOL_MONTHLY == 0.01
    assert np.sqrt(w @ sigma @ w) == pytest.approx(0.01)
    assert w @ mu > 0
    # the direction is S^-1 mu
    d = np.linalg.solve(sigma, mu)
    assert w / np.linalg.norm(w) == pytest.approx(d / np.linalg.norm(d))


def test_tangency_weights_two_factor_case_by_hand():
    """mu = (0.02, 0.01), S = diag(0.04, 0.01). S^-1 mu = (0.5, 1.0); divided by
    its sum 1.5: tw = (1/3, 2/3), tw' mu > 0 so no flip; tw' S tw = 0.04/9 +
    0.04/9 = 0.08/9; scale = 0.01 / sqrt(0.08/9); w = tw x scale =
    (0.01, 0.02) / sqrt(0.08) = (0.0353553, 0.0707107). Gross leverage 0.106,
    not 1: the unit-gross scaling would have given (1/3, 2/3)."""
    w = tangency_weights(np.array([0.02, 0.01]), np.diag([0.04, 0.01]))
    assert w == pytest.approx([0.0353553391, 0.0707106781], abs=1e-9)
    assert np.abs(w).sum() == pytest.approx(0.03 / np.sqrt(0.08), abs=1e-9)


# ------------------------------------------------------- 3. percentile legs
def test_matlab_prctile_seven_and_ten_values_by_hand():
    """MATLAB positions 100 (i - 0.5) / n. n = 7, x = 1..7: positions 7.14,
    21.43, ...; the 20th percentile sits between x1 = 1 (7.14) and x2 = 2
    (21.43): 1 + (20 - 7.143) / 14.286 = 1.9; the 80th between x6 (78.57) and
    x7 (92.86): 6.1. n = 10, x = 1..10: positions 5, 15, 25, ...: 20th = 2.5,
    80th = 8.5."""
    x7 = np.arange(1, 8, dtype=float)
    assert matlab_prctile(x7, 20) == pytest.approx(1.9)
    assert matlab_prctile(x7, 80) == pytest.approx(6.1)
    x10 = np.arange(1, 11, dtype=float)
    assert matlab_prctile(x10, 20) == pytest.approx(2.5)
    assert matlab_prctile(x10, 80) == pytest.approx(8.5)
    # ends: below the first plotting position the minimum, above the last the maximum
    assert matlab_prctile(x7, 1) == 1.0 and matlab_prctile(x7, 99) == 7.0
    # numpy's default 'linear' is a different convention; 'hazen' is MATLAB's
    assert matlab_prctile(x7, 20) != pytest.approx(np.percentile(x7, 20))
    assert matlab_prctile(x7, 20) == pytest.approx(np.percentile(x7, 20, method="hazen"))
    assert matlab_prctile(x10, 80) == pytest.approx(np.percentile(x10, 80, method="hazen"))
    # NaN ignored; one value; empty
    assert matlab_prctile(np.array([np.nan, 3.0, 1.0, 2.0]), 50) == pytest.approx(2.0)
    assert matlab_prctile(np.array([4.0]), 20) == 4.0
    assert np.isnan(matlab_prctile(np.array([]), 20))


def test_quintile_legs_seven_and_ten_bonds():
    """7 bonds, signals 1..7: bottom leg = {1} (<= 1.9), top leg = {7} (>= 6.1):
    one bond a leg, where floor(0.2 x 7) = 1 agrees. 10 bonds, signals 1..10:
    bottom {1, 2} (<= 2.5), top {9, 10} (>= 8.5)."""
    bot, top = quintile_leg_masks(np.arange(1, 8, dtype=float))
    assert list(np.where(bot)[0]) == [0] and list(np.where(top)[0]) == [6]
    bot, top = quintile_leg_masks(np.arange(1, 11, dtype=float))
    assert list(np.where(bot)[0]) == [0, 1] and list(np.where(top)[0]) == [8, 9]


def test_quintile_legs_differ_from_floor_rule_with_ties_and_odd_counts():
    """Ties at the cut: signals (1, 1, 1, 1, 5, 6, 7, 8, 9, 10). The 20th
    percentile is 1 (x2 = x3 = 1), so every bond with signal <= 1 is in the
    bottom leg: FOUR bonds, where the floor rule took two. The top leg is
    {9, 10}. Odd count without ties: 13 bonds, signals 1..13: positions
    100 (i - 0.5) / 13; the 20th percentile is between x3 (19.23) and x4
    (26.92): 3 + (20 - 19.23) / 7.69 = 3.1, so bottom = {1, 2, 3}; the 80th is
    between x10 (73.08) and x11 (80.77): 10.9, so top = {11, 12, 13}. The floor
    rule took floor(2.6) = 2 a leg."""
    s = np.array([1, 1, 1, 1, 5, 6, 7, 8, 9, 10], dtype=float)
    bot, top = quintile_leg_masks(s)
    assert bot.sum() == 4 and list(np.where(top)[0]) == [8, 9]
    s13 = np.arange(1, 14, dtype=float)
    bot, top = quintile_leg_masks(s13)
    assert list(np.where(bot)[0]) == [0, 1, 2]
    assert list(np.where(top)[0]) == [10, 11, 12]
    assert int(len(s13) * P.LS_FRAC) == 2          # floor(0.2 n), for comparison


def test_ls_weights_and_return_follow_the_percentile_legs():
    """Shuffled rows, 13 bonds: the long leg is the three highest expected
    returns, the short leg the three lowest, each equal weighted; weights sum
    to +1 and -1; ls_return is the difference of the leg means."""
    rng = np.random.default_rng(2)
    order = rng.permutation(13)
    g = pd.DataFrame({"cusip": [f"C{i:02d}" for i in order],
                      "expected": order.astype(float) + 1.0,
                      "actual": (order.astype(float) + 1.0) / 100.0})
    w = P.ls_weights(g)
    assert set(w[w > 0].index) == {"C10", "C11", "C12"}
    assert set(w[w < 0].index) == {"C00", "C01", "C02"}
    assert w[w > 0].sum() == pytest.approx(1.0) and w[w < 0].sum() == pytest.approx(-1.0)
    assert P.ls_return(g) == pytest.approx((0.11 + 0.12 + 0.13) / 3 - (0.01 + 0.02 + 0.03) / 3)
    # unequal legs with ties: 4 short bonds at -1/4, 2 long bonds at +1/2
    g2 = pd.DataFrame({"cusip": [f"B{i}" for i in range(10)],
                       "expected": [1, 1, 1, 1, 5, 6, 7, 8, 9, 10.0],
                       "actual": np.arange(10) / 100.0})
    w2 = P.ls_weights(g2)
    assert np.allclose(w2[w2 < 0].to_numpy(), -0.25) and len(w2[w2 < 0]) == 4
    assert np.allclose(w2[w2 > 0].to_numpy(), 0.5) and len(w2[w2 > 0]) == 2
    assert P.ls_return(g2) == pytest.approx((0.08 + 0.09) / 2 - (0.00 + 0.01 + 0.02 + 0.03) / 4)


def test_monthly_series_legs_and_counts_follow_the_percentile_rule():
    dates = pd.to_datetime(["2006-08-31"])
    g = pd.DataFrame({"date": dates[0], "cusip": [f"B{i}" for i in range(10)],
                      "expected": [1, 1, 1, 1, 5, 6, 7, 8, 9, 10.0],
                      "actual": np.arange(10) / 100.0})
    g["month"] = g["date"].dt.to_period("M")
    ls = g.groupby("month").apply(P.ls_return, include_groups=False)
    ms = P.monthly_series(g, ls, [0.0], [1.0], [], [], [])
    assert int(ms["n_short_leg"].iloc[0]) == 4 and int(ms["n_long_leg"].iloc[0]) == 2
    assert ms["short_leg"].iloc[0] == pytest.approx(0.015)
    assert ms["long_leg"].iloc[0] == pytest.approx(0.085)
    assert ms["long_leg"].iloc[0] - ms["short_leg"].iloc[0] == pytest.approx(ls.iloc[0])


# ------------------------------------------------------- 4. the cost
def test_cost_is_kpp_code_value_and_no_19bp_wording_remains():
    assert TC_ONE_WAY == pytest.approx(0.00189)
    src = (ROOT / "reference_pipeline" / "pipeline.py").read_text()
    body = src.replace("_19bp", "")          # column and key names are kept
    assert "19 bp" not in body and "19bp" not in body and "19 basis points" not in body
    usrc = (ROOT / "reference_pipeline" / "utils.py").read_text()
    assert "TC_ONE_WAY = 19e-4" not in usrc and "TC_ONE_WAY = 18.9e-4" in usrc
    assert "19bps" not in usrc and "19 bp " not in usrc    # the comment quoting KPP's text may say "19 basis points"
    for key in ('"tc_one_way"', '"net_sharpe_denominator"', '"tangency_weight_scaling"',
                '"tangency_net_sharpe_unit_gross"', '"quintile_legs"'):
        assert key in src, key
