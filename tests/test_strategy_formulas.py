"""
The four trading-strategy formulas, tested as pure functions.

These were inline in pipeline.py and therefore untested, which is how the
transaction cost came to be charged on the NORMALISED turnover rather than the
raw one. Each test names the KPP equation it pins.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reference_pipeline.utils import (  # noqa: E402
    TC_ONE_WAY,
    net_return,
    reported_turnover,
    smooth_weights,
    tangency_weights,
    tangency_weights_unit_gross,
    weight_turnover,
)


class TestTransactionCostConstant:

    def test_is_eighteen_point_nine_basis_points(self):
        """KPP's code charges 0.00189 (JF2_turnover_calcs.m line 2, tcost =
        0.00189); the text's "19 basis points" is its rounding."""
        assert TC_ONE_WAY == pytest.approx(0.00189)

    def test_pipeline_uses_the_shared_constant(self):
        """
        pipeline.py must not carry its own copy: a second copy is how two
        numbers that must agree stop agreeing.
        """
        src = (Path(__file__).resolve().parents[1]
               / "reference_pipeline" / "pipeline.py").read_text()
        assert "TC_ONE_WAY = 19e-4" not in src, (
            "pipeline.py has re-declared TC_ONE_WAY instead of importing it")
        assert "TC_ONE_WAY," in src, "pipeline.py no longer imports TC_ONE_WAY"


class TestTurnover:
    """KPP equations (12) and (13). The two are different numbers."""

    def test_raw_is_the_sum_of_absolute_changes(self):
        w_prev = np.array([0.5, 0.5, -0.5, -0.5])
        w_now = np.array([0.6, 0.4, -0.5, -0.5])
        assert weight_turnover(w_now, w_prev) == pytest.approx(0.2)

    def test_full_rotation_of_a_long_short_book_is_four(self):
        """Long and short legs swapped entirely: every weight moves by 1.0."""
        w_prev = np.array([1.0, -1.0])
        w_now = np.array([-1.0, 1.0])
        assert weight_turnover(w_now, w_prev) == pytest.approx(4.0)

    def test_reported_divides_by_prior_gross_weight(self):
        """
        eq (13) normalises by sum|w_{t-1}|. For a book at +1 long and -1 short
        the denominator is 2, so the reported figure is HALF the raw one. This
        factor of two is the defect the cost calculation had.
        """
        w_prev = np.array([0.5, 0.5, -0.5, -0.5])   # gross weight 2.0
        raw = 0.8
        assert reported_turnover(raw, w_prev) == pytest.approx(0.4)

    def test_reported_is_not_defined_on_an_empty_book(self):
        assert np.isnan(reported_turnover(0.5, np.zeros(3)))

    def test_no_trade_costs_nothing(self):
        w = np.array([0.3, -0.3, 0.7, -0.7])
        assert weight_turnover(w, w) == 0.0
        assert reported_turnover(weight_turnover(w, w), w) == 0.0


class TestCostEquation:
    """KPP equation (12): the cost is charged on the RAW turnover."""

    def test_cost_is_turnover_times_nineteen_bps(self):
        assert net_return(0.01, 2.0) == pytest.approx(0.01 - 2.0 * 0.00189)

    def test_net_is_never_above_gross_for_positive_turnover(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            g = float(rng.normal(0, 0.05))
            t = float(abs(rng.normal(0, 2.0)))
            assert net_return(g, t) <= g

    def test_charging_the_normalised_turnover_understates_the_cost(self):
        """
        The regression guard for the 8 Sep defect. On a book with gross weight
        2, charging eq (13)'s number instead of eq (12)'s halves the cost.
        """
        w_prev = np.array([1.0, -1.0])
        raw = weight_turnover(np.array([0.5, -1.5]), w_prev)
        norm = reported_turnover(raw, w_prev)
        correct = net_return(0.02, raw)
        wrong = net_return(0.02, norm)
        assert wrong > correct
        assert (0.02 - wrong) == pytest.approx((0.02 - correct) / 2.0)


class TestSmoothing:
    """KPP equation (14): w~_t = (1-g) w_t + g w~_{t-1}."""

    def test_gamma_zero_is_the_estimated_model(self):
        w = np.array([0.4, -0.6, 0.2])
        prev = np.array([0.9, 0.1, -1.0])
        assert smooth_weights(w, prev, 0.0) == pytest.approx(w)

    def test_gamma_one_freezes_the_book(self):
        w = np.array([0.4, -0.6, 0.2])
        prev = np.array([0.9, 0.1, -1.0])
        assert smooth_weights(w, prev, 1.0) == pytest.approx(prev)

    def test_is_a_convex_combination(self):
        w = np.array([1.0, 0.0])
        prev = np.array([0.0, 1.0])
        out = smooth_weights(w, prev, 0.3)
        assert out == pytest.approx(np.array([0.7, 0.3]))
        assert out.sum() == pytest.approx(1.0)

    def test_higher_gamma_never_increases_turnover_against_a_fixed_target(self):
        """
        The property the sweep relies on: smoothing towards last month's book
        cannot move you further from it.
        """
        rng = np.random.default_rng(1)
        w = rng.normal(size=8)
        prev = rng.normal(size=8)
        tos = [weight_turnover(smooth_weights(w, prev, g), prev)
               for g in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
        assert all(a >= b - 1e-12 for a, b in zip(tos, tos[1:])), tos
        assert tos[-1] == pytest.approx(0.0)


class TestTangencyWeightsUnitGross:
    """The COMPARISON scaling."""

    def test_unit_gross_leverage(self):
        mu = np.array([0.02, -0.01, 0.03])
        sigma = np.diag([0.04, 0.01, 0.09])
        w = tangency_weights_unit_gross(mu, sigma)
        assert np.abs(w).sum() == pytest.approx(1.0)

    def test_diagonal_case_is_mu_over_variance_normalised(self):
        mu = np.array([0.02, 0.01])
        var = np.array([0.04, 0.01])
        w = tangency_weights_unit_gross(mu, np.diag(var))
        raw = mu / var
        assert w == pytest.approx(raw / np.abs(raw).sum())

    def test_sign_follows_the_mean(self):
        mu = np.array([0.05, -0.05])
        w = tangency_weights_unit_gross(mu, np.eye(2))
        assert w[0] > 0 and w[1] < 0

    def test_singular_covariance_does_not_raise(self):
        mu = np.array([0.01, 0.01])
        sigma = np.array([[1.0, 1.0], [1.0, 1.0]])     # rank 1
        w = tangency_weights_unit_gross(mu, sigma, ridge=1e-6)
        assert np.all(np.isfinite(w))
        assert np.abs(w).sum() == pytest.approx(1.0)

    def test_ridge_is_scale_free(self):
        """
        The ridge is a fraction of the average diagonal, so rescaling the
        factors must not change the weights.
        """
        mu = np.array([0.02, -0.01, 0.03])
        sigma = np.diag([0.04, 0.01, 0.09])
        w1 = tangency_weights_unit_gross(mu, sigma, ridge=1e-4)
        w2 = tangency_weights_unit_gross(100 * mu, 10000 * sigma, ridge=1e-4)
        assert w1 == pytest.approx(w2, abs=1e-12)


class TestTangencyWeightsKPP:
    """The PRIMARY: KPP's tanptfnext.m, weights
    scaled to a 1 percent monthly target volatility (Table_4.m line 203)."""

    def test_volatility_under_the_covariance_is_one_percent(self):
        mu = np.array([0.02, -0.01, 0.03])
        sigma = np.array([[0.04, 0.01, 0.0], [0.01, 0.02, 0.005], [0.0, 0.005, 0.09]])
        w = tangency_weights(mu, sigma)
        assert np.sqrt(w @ sigma @ w) == pytest.approx(0.01)
        assert w @ mu > 0

    def test_diagonal_case_by_hand(self):
        """mu = (0.02, 0.01), variances (0.04, 0.01): S^-1 mu = (0.5, 1.0),
        sum 1.5, tw = (1/3, 2/3); tw' S tw = 0.04/9 + 0.04/9 = 0.08/9;
        scale = 0.01 / sqrt(0.08/9) = 0.03 / sqrt(0.08); so
        w = (0.01, 0.02) / sqrt(0.08) = (0.035355, 0.070711)."""
        w = tangency_weights(np.array([0.02, 0.01]), np.diag([0.04, 0.01]))
        assert w == pytest.approx(np.array([0.01, 0.02]) / np.sqrt(0.08), rel=1e-12)

    def test_sign_is_flipped_when_the_mean_is_negative(self):
        """tanptfnext.m line 11: if tw'*mu < 0, tw = -tw. With mu = (-0.02,
        -0.01) the normalised tw is the same positive vector as for +mu and
        tw' mu < 0, so the weights are negated."""
        w_pos = tangency_weights(np.array([0.02, 0.01]), np.diag([0.04, 0.01]))
        w_neg = tangency_weights(np.array([-0.02, -0.01]), np.diag([0.04, 0.01]))
        assert w_neg == pytest.approx(-w_pos)
        assert w_neg @ np.array([-0.02, -0.01]) > 0

    def test_target_vol_argument(self):
        mu = np.array([0.02, 0.01]); sigma = np.diag([0.04, 0.01])
        w = tangency_weights(mu, sigma, target_vol=0.02)
        assert np.sqrt(w @ sigma @ w) == pytest.approx(0.02)

    def test_direction_equals_the_unit_gross_direction(self):
        """Both scalings are the same vector S^-1 mu up to a positive scalar."""
        mu = np.array([0.02, -0.01, 0.03]); sigma = np.diag([0.04, 0.01, 0.09])
        a = tangency_weights(mu, sigma, ridge=1e-6)
        b = tangency_weights_unit_gross(mu, sigma, ridge=1e-6)
        assert a / np.abs(a).sum() == pytest.approx(b, abs=1e-12)

    def test_singular_covariance_does_not_raise(self):
        mu = np.array([0.01, 0.01])
        sigma = np.array([[1.0, 1.0], [1.0, 1.0]])     # rank 1
        w = tangency_weights(mu, sigma, ridge=1e-6)
        assert np.all(np.isfinite(w))
