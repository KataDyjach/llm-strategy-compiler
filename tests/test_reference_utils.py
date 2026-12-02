"""
Unit tests for reference_pipeline/utils.py, with hand-computed inputs.

The reference pipeline is the validation oracle for the whole project. These
tests are its bottom layer: each function checked against numbers small enough to verify
on paper. A toy example that a reader can recompute by hand is worth more
here than a large fixture, because the point is that the arithmetic is
inspectable, not that the coverage number moves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reference_pipeline.utils import (
    annualised_sharpe,
    cross_sectional_rank_scale,
    dts_kpp_units,
    dts_scaled_return,
)


class TestCrossSectionalRankScale:
    """KPP's code: (tiedrank - 1) / (max - 1) - 0.5 (JF2_zeroedout_aqrdata.m lines 252 to 254)."""

    def test_three_values_by_hand(self):
        # ranks 1,2,3; max 3: 0/2-0.5=-0.5, 1/2-0.5=0.0, 2/2-0.5=+0.5
        out = cross_sectional_rank_scale(pd.Series([10.0, 20.0, 30.0]))
        assert out.tolist() == pytest.approx([-0.5, 0.0, 0.5])

    def test_scale_is_rank_based_not_value_based(self):
        # An outlier changes values, not ranks: output must be identical.
        a = cross_sectional_rank_scale(pd.Series([1.0, 2.0, 3.0]))
        b = cross_sectional_rank_scale(pd.Series([1.0, 2.0, 3000.0]))
        assert a.tolist() == b.tolist()

    def test_ties_get_the_average_rank(self):
        # ranks (1.5, 1.5, 3); max 3: 0.5/2-0.5=-0.25 twice, then 2/2-0.5=+0.5 (MATLAB tiedrank)
        out = cross_sectional_rank_scale(pd.Series([5.0, 5.0, 9.0]))
        assert out.tolist() == pytest.approx([-0.25, -0.25, 0.5])

    def test_ties_at_the_top_use_the_largest_rank_present(self):
        # ranks (1, 2.5, 2.5); max 2.5: -0.5, then 1.5/1.5-0.5=+0.5 twice
        out = cross_sectional_rank_scale(pd.Series([1.0, 7.0, 7.0]))
        assert out.tolist() == pytest.approx([-0.5, 0.5, 0.5])

    def test_nan_is_preserved_and_excluded(self):
        # Non-null values 7 and 9: ranks 1, 2; max 2 -> -0.5, +0.5
        out = cross_sectional_rank_scale(pd.Series([7.0, np.nan, 9.0]))
        assert out.iloc[0] == pytest.approx(-0.5)
        assert np.isnan(out.iloc[1])
        assert out.iloc[2] == pytest.approx(0.5)

    def test_all_nan_cross_section_passes_through(self):
        out = cross_sectional_rank_scale(pd.Series([np.nan, np.nan]))
        assert out.isna().all()

    def test_single_value_is_nan_as_in_matlab(self):
        # 0 / 0 in KPP's code
        assert np.isnan(cross_sectional_rank_scale(pd.Series([3.0])).iloc[0])

    def test_output_reaches_both_bounds(self):
        # the closed interval [-0.5, 0.5] of KPP p.1979
        out = cross_sectional_rank_scale(pd.Series(range(100), dtype=float))
        assert out.min() == pytest.approx(-0.5)
        assert out.max() == pytest.approx(0.5)
        assert out.mean() == pytest.approx(0.0)


class TestDtsScaledReturn:
    """(ret - hedge) / max(4.25 x dur x cs, 0.25): KPP's DtS in KPP's units."""

    def test_matches_kpp_code_formula(self):
        # JF2_zeroedout_aqrdata.m: DTS = DURATION .* OAS(bp) ./ 1000 ./ (1/0.425)
        dur, oas_bp = 5.0, 150.0
        kpp = dur * oas_bp / 1000 / (1 / 0.425)
        assert dts_kpp_units(dur, oas_bp / 10_000) == pytest.approx(kpp)
        assert kpp == pytest.approx(0.31875)

    def test_unfloored_case_by_hand(self):
        # DtS = 4.25 x 5 x 0.02 = 0.425 > 0.25; 0.01 / 0.425
        out = dts_scaled_return(np.array([0.02]), np.array([0.01]),
                                np.array([5.0]), np.array([0.02]))
        assert out[0] == pytest.approx(0.01 / 0.425)

    def test_floored_case_by_hand(self):
        # DtS = 4.25 x 4 x 0.01 = 0.17 < 0.25 -> divide by 0.25: 0.01/0.25 = 0.04
        out = dts_scaled_return(np.array([0.02]), np.array([0.01]),
                                np.array([4.0]), np.array([0.01]))
        assert out[0] == pytest.approx(0.04)

    def test_floor_boundary(self):
        # 4.25 x 2 x 0.03 = 0.255 just above the floor; 4.25 x 2 x 0.025 = 0.2125 below.
        out = dts_scaled_return(np.array([0.01, 0.01]), np.array([0.0, 0.0]),
                                np.array([2.0, 2.0]), np.array([0.03, 0.025]))
        assert out[0] == pytest.approx(0.01 / 0.255)
        assert out[1] == pytest.approx(0.01 / 0.25)

    def test_negative_spread_is_floored_not_sign_flipped(self):
        # cs < 0 makes raw DtS negative; the max must floor it at 0.25,
        # not divide by a negative number and flip the return's sign.
        out = dts_scaled_return(np.array([0.02]), np.array([0.01]),
                                np.array([4.0]), np.array([-0.05]))
        assert out[0] == pytest.approx(0.04)
        assert out[0] > 0

    def test_loss_stays_a_loss(self):
        # DtS = 4.25 x 5 x 0.1 = 2.125
        out = dts_scaled_return(np.array([-0.02]), np.array([0.0]),
                                np.array([5.0]), np.array([0.1]))
        assert out[0] == pytest.approx(-0.02 / 2.125)


class TestAnnualisedSharpe:
    """(mean / std) * sqrt(12). The standard deviation divides by N, as data/CorpBond_JF_public-1/sharpe.m line 31
    (nanstd(Asset, 1)); ddof=1 is available as an argument."""

    def test_three_months_by_hand(self):
        # mean 0.02, std(ddof=0) = 0.01 x sqrt(2/3) -> 2 * sqrt(12) * sqrt(3/2)
        s = annualised_sharpe(np.array([0.01, 0.02, 0.03]))
        assert s == pytest.approx(2 * np.sqrt(12) * np.sqrt(1.5))

    def test_ddof_is_zero_as_sharpe_m(self):
        # sharpe.m line 31: the population standard deviation (divisor N)
        s = annualised_sharpe(np.array([0.01, 0.02, 0.03]))
        assert s == pytest.approx(0.02 / np.std([0.01, 0.02, 0.03]) * np.sqrt(12))
        assert s != pytest.approx(0.02 / np.std([0.01, 0.02, 0.03], ddof=1) * np.sqrt(12))

    def test_ddof_one_on_request(self):
        # the alternative divisor: mean 0.02, std(ddof=1) 0.01 -> 2 * sqrt(12)
        assert annualised_sharpe(np.array([0.01, 0.02, 0.03]), ddof=1) == pytest.approx(2 * np.sqrt(12))

    def test_sign_follows_the_mean(self):
        assert annualised_sharpe(np.array([-0.01, -0.02, -0.03])) < 0

    def test_nan_months_are_dropped_not_propagated(self):
        s = annualised_sharpe(np.array([0.01, np.nan, 0.02, 0.03, np.nan]))
        assert s == pytest.approx(2 * np.sqrt(12) * np.sqrt(1.5))

    def test_fewer_than_two_observations_is_nan(self):
        assert np.isnan(annualised_sharpe(np.array([0.01])))
        assert np.isnan(annualised_sharpe(np.array([np.nan, 0.01])))
        assert np.isnan(annualised_sharpe(np.array([])))

    def test_scale_invariance(self):
        # Sharpe is unitless: scaling the return series (e.g. the 3-4x DtS
        # leverage difference between panels) must not change it. This is
        # why gross Sharpe is the cross-implementation comparable while mean
        # and volatility are not.
        base = np.array([0.01, 0.03, -0.02, 0.02])
        assert annualised_sharpe(base * 3.7) == pytest.approx(
            annualised_sharpe(base))
