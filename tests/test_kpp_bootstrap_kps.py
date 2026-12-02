"""
Tests for reference_pipeline/kpp_bootstrap.py, the KPS managed-portfolio wild
bootstrap. Synthetic data
only; the whole file runs in well under a minute.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_pipeline"))
import kpp_bootstrap as kb  # noqa: E402

T, N, K = 60, 150, 2
NAMES = ["zero_char", "strong_char", "c2", "c3", "const"]


def _panel(seed, alpha=None, zero_row=None):
    """Bond panel with L = 5 instruments, the last one the constant."""
    rng = np.random.default_rng(seed)
    periods = np.repeat(np.arange(T), N)
    Z = np.column_stack([rng.normal(size=(T * N, 4)), np.ones(T * N)])
    G = rng.normal(size=(5, K)) * 0.5
    G[1] = [3.0, -3.0]                       # a strong characteristic
    if zero_row is not None:
        G[zero_row] = 0.0
    F = rng.normal(size=(T, K)) * 0.05 + 0.01
    r = np.einsum("nk,nk->n", Z @ G, F[periods]) + rng.normal(scale=0.1, size=T * N)
    if alpha is not None:
        r = r + Z @ alpha
    return Z, r, periods


@pytest.fixture(scope="module")
def null_panel():
    return _panel(21, zero_row=0)


def test_managed_portfolios_match_definition(null_panel):
    Z, r, periods = null_panel
    Q, W, n_t = kb.managed_portfolios(Z, r, periods)
    i = periods == 7
    assert np.allclose(Q[:, 7], Z[i].T @ r[i] / i.sum())
    assert np.allclose(W[:, :, 7], Z[i].T @ Z[i] / i.sum())
    assert n_t[7] == i.sum()


@pytest.mark.parametrize("intercept", [False, True])
def test_gamma_beta_is_orthonormal(null_panel, intercept):
    Z, r, periods = null_panel
    Q, W, n_t = kb.managed_portfolios(Z, r, periods)
    Gb, Ga, F = kb.fit_portfolios(Q, W, n_t, K, intercept)
    assert np.max(np.abs(Gb.T @ Gb - np.eye(K))) < 1e-8
    assert np.all(F.mean(axis=1) > 0)                 # sign convention
    if intercept:
        assert np.max(np.abs(Gb.T @ Ga)) < 1e-8       # alpha orthogonal to beta


def test_alpha_null_not_rejected(null_panel):
    Z, r, periods = null_panel
    p, w, draws = kb.bootstrap_alpha(Z, r, periods, K, n_sim=50, seed=1, verbose=False)
    assert draws.shape == (50,)
    assert p > 10.0, (p, w)


def test_alpha_large_is_rejected():
    Z, r, periods = _panel(22, alpha=np.array([0.0, 0.0, 0.0, 0.05, 0.0]))
    p, w, _ = kb.bootstrap_alpha(Z, r, periods, K, n_sim=50, seed=1, verbose=False)
    assert p <= 2.0, (p, w)


def test_beta_zero_row_large_p_strong_row_small_p(null_panel):
    Z, r, periods = null_panel
    rows = kb.bootstrap_gamma_beta(Z, r, periods, K, NAMES, n_sim=40, seed=3,
                                   verbose=False)
    res = {name: (w, p) for name, w, p in rows}
    assert len(rows) == 5 and rows[0][1] >= rows[-1][1]   # sorted by W descending
    assert res["zero_char"][1] > 10.0, res
    assert res["strong_char"][1] <= 2.5, res


def test_fixed_seed_is_deterministic(null_panel):
    Z, r, periods = null_panel
    a = kb.bootstrap_alpha(Z, r, periods, K, n_sim=15, seed=7, verbose=False)
    b = kb.bootstrap_alpha(Z, r, periods, K, n_sim=15, seed=7, verbose=False)
    assert a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])
    g1 = kb.bootstrap_gamma_beta(Z, r, periods, K, NAMES, n_sim=5, seed=7, verbose=False)
    g2 = kb.bootstrap_gamma_beta(Z, r, periods, K, NAMES, n_sim=5, seed=7, verbose=False)
    assert g1 == g2


def test_wild_multiplier_unit_variance():
    w = kb._wild_draw(np.random.default_rng(0), 400_000)
    assert abs(w.mean()) < 0.01 and abs(w.std() - 1.0) < 0.01
