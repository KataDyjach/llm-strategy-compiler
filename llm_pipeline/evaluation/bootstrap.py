"""
Circular block bootstrap test for paper-to-backtest recoverability.

The recoverability criterion (interim report section 4.7.2): a generated
implementation is recoverable when its performance is within sampling noise
of the reference pipeline, assessed by "a circular block bootstrap test of
the difference in monthly return streams". This module is that test,
implemented and validated BEFORE Stage 2 exists, so the pass/fail instrument
is trusted before anything is judged with it.

Method
------
Given two aligned monthly return series a_t (generated) and b_t (reference),
form the difference d_t = a_t - b_t. The null hypothesis is E[d] = 0: the
implementations produce the same mean return up to noise. Monthly financial
returns are serially dependent, so iid resampling understates the variance
of the mean; the CIRCULAR block bootstrap resamples contiguous blocks of d,
wrapping around the end of the sample so every observation appears in the
same number of blocks and no boundary observation is under-sampled.

The p-value is computed from the bootstrap distribution of the mean under
the null (the resampled means centred on the observed mean), two-sided.
Block length defaults to ceil(n^(1/3)), the standard rate-optimal order for
the block bootstrap; the tests assert the conclusion is insensitive to
doubling it, which is the practical check that matters.

The test is deliberately about the MEAN of the difference stream. Volatility
and Sharpe comparisons are reported alongside as descriptive statistics;
formalising every metric would multiply hypotheses without changing the
decision, since a wrong implementation shows up first in the return stream
itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    n_months: int
    mean_diff: float
    p_value: float
    ci_low: float
    ci_high: float
    block_length: int
    n_boot: int
    recovered: bool

    def summary(self) -> str:
        verdict = "RECOVERED" if self.recovered else "NOT RECOVERED"
        return (
            f"{verdict}: mean monthly difference {self.mean_diff:+.5f} "
            f"(95% CI [{self.ci_low:+.5f}, {self.ci_high:+.5f}]), "
            f"p={self.p_value:.4f}, n={self.n_months} months, "
            f"block={self.block_length}, B={self.n_boot}"
        )


def circular_block_bootstrap_test(
    generated: np.ndarray,
    reference: np.ndarray,
    n_boot: int = 10_000,
    block_length: int | None = None,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """
    Test H0: the generated and reference return streams share a mean.

    Parameters
    ----------
    generated, reference : aligned monthly return series (same months, same
        order). NaNs are dropped pairwise.
    n_boot       : bootstrap replications.
    block_length : block size; default ceil(n^(1/3)).
    alpha        : two-sided size; recovered = (p_value >= alpha).
    seed         : RNG seed, fixed so a recoverability verdict is reproducible.
    """
    a = np.asarray(generated, dtype=float)
    b = np.asarray(reference, dtype=float)
    if a.shape != b.shape:
        raise ValueError(
            f"series must be aligned: got lengths {len(a)} and {len(b)}. "
            "Align on months before testing; silently truncating would "
            "compare different periods."
        )
    keep = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[keep]
    n = len(d)
    if n < 24:
        raise ValueError(
            f"only {n} paired months; a block bootstrap on fewer than 24 "
            "observations has no meaningful blocks to resample"
        )

    L = block_length if block_length is not None else math.ceil(n ** (1 / 3))
    L = max(1, min(L, n))
    n_blocks = math.ceil(n / L)

    rng = np.random.default_rng(seed)
    # Circular: blocks may start anywhere; indices wrap modulo n.
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(L)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n   # (B, nb, L)
    samples = d[idx].reshape(n_boot, -1)[:, :n]               # trim to n
    boot_means = samples.mean(axis=1)

    observed = float(d.mean())
    # Null distribution: bootstrap means centred at zero.
    null = boot_means - observed
    p = float((np.abs(null) >= abs(observed)).mean())
    lo, hi = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])

    return BootstrapResult(
        n_months=n, mean_diff=observed, p_value=p,
        ci_low=float(lo), ci_high=float(hi),
        block_length=L, n_boot=n_boot,
        recovered=bool(p >= alpha),
    )
