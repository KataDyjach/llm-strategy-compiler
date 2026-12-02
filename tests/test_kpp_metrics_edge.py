"""
Edge cases for kpp_metrics.py that the four original self-tests did not reach.

The originals were all balanced: every asset had the same number of
observations, so equation (7)'s count weighting was never exercised against a
plain mean and could have been wrong without any test noticing.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_pipeline"))
import kpp_metrics as km  # noqa: E402


def test_unbalanced_panel_weights_by_observation_count():
    """
    KPP equation (7): "Because individual bonds differ in their number of
    nonmissing time-series observations (Ti), we report the WEIGHTED-AVERAGE
    time-series R2."

    Asset A has 4 observations and a per-asset R2 of 0.5.
    Asset B has 1 observation  and a per-asset R2 of 0.0.
    Weighted by count:  (4*0.5 + 1*0.0) / 5 = 0.40
    Plain mean would be (0.5 + 0.0) / 2      = 0.25
    The two differ, so this test distinguishes them.
    """
    a = [2.0, 2.0, 2.0, 2.0, 3.0]
    f = [2.0 - np.sqrt(2.0)] * 4 + [0.0]      # per-obs squared error 2 on A
    i = ["A", "A", "A", "A", "B"]
    t = [0, 1, 2, 3, 0]
    m = km.fit_metrics(a, f, i, t)
    assert m["ts_r2"] == pytest.approx(40.0, abs=1e-6)
    assert m["ts_r2"] != pytest.approx(25.0, abs=1e-6)


def test_missing_values_are_dropped_not_zero_filled():
    """A NaN must remove the observation, not enter the sums as zero."""
    a = [2.0, 4.0, np.nan, 8.0]
    f = [1.0, 3.0, 5.0, 7.0]
    i = [0, 1, 0, 1]
    t = [0, 0, 1, 1]
    m = km.fit_metrics(a, f, i, t)
    assert m["n_obs"] == 3
    # total R2 on the surviving three: 1 - 3/(4+16+64) = 0.964285...
    assert m["total_r2"] == pytest.approx(100 * (1 - 3 / 84.0), abs=1e-8)


def test_single_period_gives_a_defined_cross_section_r2():
    """One period must not produce NaN; the average over periods is over one."""
    m = km.fit_metrics([2.0, 4.0], [1.0, 3.0], [0, 1], [0, 0])
    assert np.isfinite(m["cs_r2"])
    assert m["cs_r2"] == pytest.approx(100 * (1 - 2 / 20.0), abs=1e-8)
    assert m["n_periods"] == 1


def test_single_asset_gives_a_defined_time_series_r2():
    m = km.fit_metrics([2.0, 6.0], [1.0, 5.0], [0, 0], [0, 1])
    assert np.isfinite(m["ts_r2"])
    assert m["ts_r2"] == pytest.approx(100 * (1 - 2 / 40.0), abs=1e-8)
    assert m["n_assets"] == 1


def test_zero_denominator_is_skipped_not_infinite():
    """
    An asset whose realised returns are all exactly zero has a zero
    denominator in equation (7). It must be excluded, not produce inf or NaN
    that poisons the whole statistic.
    """
    a = [0.0, 0.0, 2.0, 6.0]
    f = [0.1, 0.1, 1.0, 5.0]
    i = ["Z", "Z", "G", "G"]
    t = [0, 1, 0, 1]
    m = km.fit_metrics(a, f, i, t)
    assert np.isfinite(m["ts_r2"])
    # only G contributes: 1 - 2/40 = 0.95
    assert m["ts_r2"] == pytest.approx(95.0, abs=1e-8)


def test_empty_input_returns_nan_not_an_exception():
    m = km.fit_metrics([], [], [], [])
    assert np.isnan(m["total_r2"])
    assert m["n_obs"] == 0


def test_relative_pricing_error_is_an_error_so_lower_is_better():
    """
    KPP p.1976: "the framework represents a better asset pricing model when
    the relative pricing error value is LOWER." A model with a smaller average
    error must score lower, which is the opposite direction to the R2s.
    """
    a = [2.0, 4.0, 6.0, 8.0]
    good = [2.1, 4.1, 6.1, 8.1]        # alpha 0.1 each
    bad = [3.0, 5.0, 7.0, 9.0]         # alpha 1.0 each
    i, t = [0, 1, 0, 1], [0, 0, 1, 1]
    mg = km.fit_metrics(a, good, i, t)
    mb = km.fit_metrics(a, bad, i, t)
    assert mg["rel_pricing_error"] < mb["rel_pricing_error"]


def test_managed_portfolio_divides_by_the_period_count():
    """
    KPP equation (4): x_{t+1} = Z_t' r_{t+1} / N_{t+1}, "normalized by the
    number of non-missing bond observations each month". A month with twice
    the bonds must not produce twice the portfolio return.
    """
    r = np.ones(6)
    Z = np.ones((6, 1))
    t = np.array([0, 0, 1, 1, 1, 1])     # 2 bonds then 4 bonds
    mp = km.managed_portfolios(r, r, t, Z, ["const"])
    assert mp["a"].nunique() == 1
    assert mp["a"].iloc[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Bootstrap validity. The tests above check the STATISTIC; these check the
# TEST. A bootstrap can compute a correct statistic and still reject far too
# often, which would make every p-value in the dissertation meaningless.
# ---------------------------------------------------------------------------
import kpp_bootstrap as kb  # noqa: E402


def _panel(seed, T=40, N=80, L=4, K=2, alpha=None):
    rng = np.random.default_rng(seed)
    periods = np.repeat(np.arange(T), N)
    Z = rng.normal(size=(T * N, L))
    G = rng.normal(size=(L, K))
    F = rng.normal(size=(T, K)) * 0.05
    r = np.einsum("nk,nk->n", Z @ G, F[periods]) + rng.normal(scale=0.01, size=T * N)
    if alpha is not None:
        r = r + Z @ alpha
    return Z, r, periods, K


def test_the_null_is_actually_imposed_not_merely_small():
    """
    The restricted fit must hold Gamma-alpha at EXACTLY zero. If the
    restriction leaks, the bootstrap draws come from the wrong distribution
    and every p-value is wrong, in a way no amount of simulation reveals.
    """
    Z, r, periods, K = _panel(11)
    Q, W, n_t = kb.managed_portfolios(Z, r, periods)
    G, Ga, F = kb.fit_portfolios(Q, W, n_t, K, False)
    assert np.all(Ga == 0.0), "the restricted fit produced a non-zero alpha"
    # the normalisation KPP p.1973 impose: Gamma_beta' Gamma_beta = I
    assert np.allclose(G.T @ G, np.eye(K), atol=1e-8)


def test_seed_reproducibility():
    """Two runs at the same seed must give the identical p-value, or nothing
    in the dissertation is reproducible."""
    Z, r, periods, K = _panel(12)
    p1, w1, _ = kb.bootstrap_alpha(Z, r, periods, K, n_sim=20, seed=7, verbose=False)
    p2, w2, _ = kb.bootstrap_alpha(Z, r, periods, K, n_sim=20, seed=7, verbose=False)
    assert p1 == p2 and w1 == w2
    p3, _, _ = kb.bootstrap_alpha(Z, r, periods, K, n_sim=20, seed=8, verbose=False)
    assert isinstance(p3, float)


def test_wild_multiplier_is_mean_zero_unit_variance():
    rng = np.random.default_rng(3)
    w = kb._wild_draw(rng, 500_000)
    assert abs(w.mean()) < 0.01
    assert abs(w.std() - 1.0) < 0.01


@pytest.mark.slow
def test_bootstrap_size_is_close_to_nominal():
    """
    SIZE. Under the null the test must reject 5 per cent of the time at the
    5 per cent level. A test that rejects 30 per cent of the time would pass
    every other test in this file and would invalidate the whole appendix.

    Expensive: 60 panels x 60 refits. Marked slow; run with
        pytest -m slow tests/test_kpp_metrics_edge.py
    """
    rejects = 0
    trials = 60
    for s in range(trials):
        Z, r, periods, K = _panel(1000 + s, T=25, N=50, L=3, K=2)
        p, _, _ = kb.bootstrap_alpha(Z, r, periods, K, n_sim=60, seed=s,
                                     verbose=False)
        rejects += (p < 5.0)
    rate = rejects / trials
    assert rate < 0.20, (
        f"rejection rate under the null is {100*rate:.0f} per cent against a "
        "nominal 5 per cent; the bootstrap is over-rejecting")
