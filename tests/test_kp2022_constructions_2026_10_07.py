"""The KP2022 comparison: the window functions of build_kp2022_chars.py against direct per-cell formulas."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_pipeline"))
from build_kp2022_chars import MOM_MIN, MOM_WIN, rolling_sum, window_stats  # noqa: E402


def _matlab_quantile(x, p):
    x = np.sort(x)
    n = len(x)
    pos = p * n + 0.5
    if pos < 1:
        return x[0]
    j = int(np.floor(pos))
    fr = pos - j
    return x[j - 1] * (1 - fr) + x[min(j, n - 1)] * fr


def test_windows_match_direct_formulas():
    rng = np.random.default_rng(7)
    A = rng.standard_t(4, size=(5, 60)) * 0.02
    A[rng.random(A.shape) < 0.2] = np.nan
    valid = np.isfinite(A)
    # the build's window and minimum, pinned (all six months required)
    assert (MOM_WIN, MOM_MIN) == (6, 6)
    mom = rolling_sum(A, valid, MOM_WIN, MOM_MIN)
    sd, sk, q = window_stats(A, valid)
    for i in range(A.shape[0]):
        for t in range(A.shape[1]):
            w6 = A[i, max(0, t - 5):t + 1]
            w6 = w6[np.isfinite(w6)]
            assert (np.isnan(mom[i, t]) if len(w6) < 6 else np.isclose(mom[i, t], w6.sum()))
            w = A[i, max(0, t - 35):t + 1]
            w = w[np.isfinite(w)]
            if len(w) < 12:
                assert np.isnan(sd[i, t]) and np.isnan(q[i, t])
                continue
            d = w - w.mean()
            assert np.isclose(sd[i, t], w.std(ddof=1))
            assert np.isclose(sk[i, t], (d ** 3).mean() / (d ** 2).mean() ** 1.5)
            assert np.isclose(q[i, t], _matlab_quantile(w, 0.05))


def test_matlab_quantile_reference_values():
    # MATLAB: quantile(1:20, 0.05) = 1.5; quantile(1:12, 0.05) = 1.1 (position 0.05 x 12 + 0.5 = 1.1)
    assert np.isclose(_matlab_quantile(np.arange(1.0, 21.0), 0.05), 1.5)
    assert np.isclose(_matlab_quantile(np.arange(1.0, 13.0), 0.05), 1.1)
