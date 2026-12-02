"""
Validation of the recoverability instrument itself.

The circular block bootstrap decides, for the whole project, whether a
generated backtest "recovered" the paper. An instrument with that authority
is validated before anything is judged with it: a self-comparison must pass,
a genuinely different stream must fail, and the verdict must not hinge on
the block-length default. Sizes and effect magnitudes below are chosen to
resemble the real use case (roughly 200 months of monthly returns).
"""

from __future__ import annotations

import numpy as np
import pytest

from llm_pipeline.evaluation.bootstrap import circular_block_bootstrap_test


def _ar1(n, rho=0.3, sigma=0.02, mu=0.01, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, sigma, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return mu + x


class TestVerdicts:

    def test_identical_streams_are_recovered(self):
        r = _ar1(205)
        res = circular_block_bootstrap_test(r, r.copy())
        assert res.recovered
        assert res.mean_diff == 0.0
        assert res.p_value == 1.0

    def test_small_implementation_noise_is_recovered(self):
        # A correct re-implementation differing by numerical jitter far below
        # the return volatility must not be rejected.
        r = _ar1(205)
        jitter = np.random.default_rng(2).normal(0, 1e-6, len(r))
        res = circular_block_bootstrap_test(r + jitter, r)
        assert res.recovered

    def test_systematic_level_shift_is_not_recovered(self):
        # 50bps/month of missing return (e.g. a dropped cost term or a wrong
        # leg) against ~2% monthly vol over 205 months: the instrument must
        # catch exactly this magnitude, since it is the size of error the
        # look-ahead and return-space defects produced.
        r = _ar1(205)
        res = circular_block_bootstrap_test(r + 0.005, r)
        assert not res.recovered
        assert res.p_value < 0.05

    def test_sign_flipped_strategy_is_not_recovered(self):
        r = _ar1(205, mu=0.02)
        res = circular_block_bootstrap_test(-r, r)
        assert not res.recovered


class TestInstrumentProperties:

    def test_verdict_is_reproducible(self):
        r = _ar1(205)
        a = circular_block_bootstrap_test(r + 0.001, r, seed=0)
        b = circular_block_bootstrap_test(r + 0.001, r, seed=0)
        assert a == b

    def test_conclusion_survives_doubling_the_block_length(self):
        # The block length is a tuning constant, not a result. If the verdict
        # flips when it doubles, the finding is an artefact of the default.
        r = _ar1(205)
        base = circular_block_bootstrap_test(r + 0.005, r)
        doubled = circular_block_bootstrap_test(
            r + 0.005, r, block_length=base.block_length * 2)
        assert base.recovered == doubled.recovered

    def test_autocorrelation_widens_the_interval(self):
        # The reason for BLOCKS: dependent months carry less information than
        # iid months, so the CI under blocks must be wider than under L=1.
        r = _ar1(205, rho=0.6)
        zero = np.zeros_like(r)
        iid = circular_block_bootstrap_test(r, zero, block_length=1)
        blk = circular_block_bootstrap_test(r, zero)
        assert (blk.ci_high - blk.ci_low) > (iid.ci_high - iid.ci_low)

    def test_nan_months_are_dropped_pairwise(self):
        r = _ar1(205)
        a, b = r.copy(), r.copy()
        a[3] = np.nan
        b[10] = np.nan
        res = circular_block_bootstrap_test(a, b)
        assert res.n_months == 203

    def test_misaligned_series_are_rejected_loudly(self):
        with pytest.raises(ValueError, match="aligned"):
            circular_block_bootstrap_test(np.zeros(100), np.zeros(99))

    def test_too_short_a_sample_is_rejected(self):
        with pytest.raises(ValueError, match="24"):
            circular_block_bootstrap_test(np.zeros(10), np.zeros(10))

    def test_summary_names_the_verdict(self):
        r = _ar1(205)
        assert "RECOVERED" in circular_block_bootstrap_test(r, r).summary()
