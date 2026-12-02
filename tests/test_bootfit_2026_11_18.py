"""The fit settings of the two bootstrap tests follow KPP's Table_3.m:
tolerance 1e-4, at most 1,000 iterations, and a loop that ends on the largest change over Gamma AND the factors, with and without an
intercept. One file for every place that fits a model in reference_pipeline/kpp_bootstrap.py."""
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
pytest.importorskip("ipca")
import kpp_bootstrap as kb  # noqa: E402
from ipca import InstrumentedPCA  # noqa: E402

SRC = (ROOT / "reference_pipeline" / "kpp_bootstrap.py").read_text()


def _portfolios(seed=5, T=50, N=120, L=5, K=2, alpha=0.0):
    rng = np.random.default_rng(seed)
    periods = np.repeat(np.arange(T), N)
    Z = np.column_stack([rng.normal(size=(T * N, L - 1)), np.ones(T * N)])
    G = rng.normal(size=(L, K))
    F = rng.normal(size=(T, K)) * 0.05 + 0.02
    r = np.einsum("nk,nk->n", Z @ G, F[periods]) + rng.normal(scale=0.05, size=T * N) + alpha * Z[:, 0]
    return kb.managed_portfolios(Z, r, periods), K


def _by_hand(model, Q, W, n_t, psf, Gamma, Factors, tol, max_iter):
    """Table_3.m's loop written out: update, compare Gamma and the factors with the previous ones, count."""
    G_old, F_old, it, t = np.array(Gamma, float), np.array(Factors, float), 0, 1.0
    while it <= max_iter and t > tol:
        G_new, F_new = model._ALS_fit_portfolio(G_old, Q, W, n_t, PSF=psf)
        t = max(np.max(np.abs(G_new - G_old)), np.max(np.abs(F_new - F_old)))
        G_old, F_old, it = G_new, F_new, it + 1
    return G_old, F_old, it


def test_settings_are_those_of_table_3():
    assert kb.BOOT_ALS_TOL == 1e-4 and kb.BOOT_ALS_MAX_ITER == 1000
    for intercept in (False, True):
        m = kb._model(2, intercept, 50)
        assert isinstance(m, kb._TableThreeStop) and m.iter_tol == 1e-4 and m.max_iter == 1000
    sig = inspect.signature(kb._model)
    assert sig.parameters["iter_tol"].default == 1e-4 and sig.parameters["max_iter"].default == 1000


def test_every_fit_in_the_module_goes_through_the_one_model():
    """No second place can hold other settings: the package class is constructed nowhere, and every model comes from _model."""
    assert "= InstrumentedPCA(" not in SRC and "iter_tol=10e-6" not in SRC and "max_iter=10000" not in SRC
    assert len(re.findall(r"\b_TableThreeStop\(", SRC)) == 2          # the class statement and the one construction in _model
    assert not re.findall(r"_model\([^)]*iter_tol|_model\([^)]*max_iter", SRC.split("def _model", 1)[1])   # no caller overrides them
    assert SRC.count("model._fit_ipca(") == 1                          # one call, in fit_portfolios


def test_with_an_intercept_the_loop_ends_on_gamma_and_the_factors():
    (Q, W, n_t), K = _portfolios(alpha=0.02)
    T = Q.shape[1]
    Gr, _, Fr = kb.fit_portfolios(Q, W, n_t, K, False)
    G0 = np.column_stack([Gr, np.zeros(Gr.shape[0])])
    m = kb._model(K, True, T)
    Gb, Ga, F = kb.fit_portfolios(Q, W, n_t, K, True, G0, m, Fr)
    Gh, Fh, n_hand = _by_hand(kb._model(K, True, T), Q, W, n_t, np.ones((1, T)), G0, Fr, 1e-4, 1000)
    assert m.n_updates_ == n_hand
    assert np.array_equal(np.column_stack([Gb, Ga]), np.asarray(Gh)) and np.array_equal(F, np.asarray(Fh)[:K])
    # the package's own rule (Gamma alone with an intercept) stops no later; the two rules are not the same rule
    pk = InstrumentedPCA(n_factors=K, intercept=True, iter_tol=1e-4, max_iter=1000)
    pk.metad, pk.n_factors_eff, pk.PSFcase, pk.has_PSF = {"T": T}, K + 1, True, False
    G_old, n_pkg, t = np.array(G0, float), 0, 1.0
    while n_pkg <= 1000 and t > 1e-4:
        G_new, _ = pk._ALS_fit_portfolio(G_old, Q, W, n_t, PSF=np.ones((1, T)))
        t, G_old, n_pkg = np.max(np.abs(G_new - G_old)), G_new, n_pkg + 1
    assert n_pkg <= m.n_updates_


def test_without_an_intercept_the_fit_equals_the_package_loop():
    (Q, W, n_t), K = _portfolios()
    T = Q.shape[1]
    Gb, _, F = kb.fit_portfolios(Q, W, n_t, K, False)
    pk = InstrumentedPCA(n_factors=K, intercept=False, iter_tol=1e-4, max_iter=1000)
    pk.metad, pk.n_factors_eff, pk.PSFcase, pk.has_PSF = {"T": T}, K, False, False
    Gp, Fp = pk._fit_ipca(Q=Q, W=W, val_obs=n_t, PSF=None, quiet=True, data_type="portfolio")
    assert np.array_equal(Gb, np.asarray(Gp)[:, :K]) and np.array_equal(F, np.asarray(Fp)[:K])


def test_at_most_max_iter_plus_one_updates():
    (Q, W, n_t), K = _portfolios()
    m = kb._model(K, False, Q.shape[1], iter_tol=0.0, max_iter=3)
    kb.fit_portfolios(Q, W, n_t, K, False, model=m)
    assert m.n_updates_ == 4        # "while iter <= MaxIterations": counts 0, 1, 2, 3


def test_the_factor_start_enters_the_first_check():
    (Q, W, n_t), K = _portfolios()
    T = Q.shape[1]
    tight = kb._model(K, False, T, iter_tol=1e-13, max_iter=5000)
    Gc, _, Fc = kb.fit_portfolios(Q, W, n_t, K, False, model=tight)          # converged
    near = kb._model(K, False, T)
    kb.fit_portfolios(Q, W, n_t, K, False, Gc, near, Fc)
    assert near.n_updates_ == 1                                               # Gamma and factors both unchanged: one update
    far = kb._model(K, False, T)
    kb.fit_portfolios(Q, W, n_t, K, False, Gc, far, Fc + 1.0)
    assert far.n_updates_ == 2                                                # the factor start is far: a second update is needed
    none = kb._model(K, False, T)
    kb.fit_portfolios(Q, W, n_t, K, False, Gc, none)
    assert none.n_updates_ == 1                                               # no factor start: the first check looks at Gamma alone


def test_both_tests_run_and_repeat_with_the_new_settings():
    rng = np.random.default_rng(3)
    T, N, L, K = 40, 100, 4, 2
    periods = np.repeat(np.arange(T), N)
    Z = np.column_stack([rng.normal(size=(T * N, L - 1)), np.ones(T * N)])
    r = np.einsum("nk,nk->n", Z @ rng.normal(size=(L, K)), (rng.normal(size=(T, K)) * 0.05 + 0.02)[periods]) + rng.normal(scale=0.05, size=T * N)
    names = [f"c{i}" for i in range(L)]
    a = kb.bootstrap_both(Z, r, periods, K, names, n_sim=20, seed=1, n_jobs=1, verbose=False, alpha_mode="kpp_code")
    b = kb.bootstrap_both(Z, r, periods, K, names, n_sim=20, seed=1, n_jobs=1, verbose=False, alpha_mode="kpp_code")
    assert a[0] == b[0] and a[1] == b[1] and [x[:3] for x in a[2]] == [x[:3] for x in b[2]]
    assert 0.0 <= a[0] <= 100.0 and len(a[2]) == L
