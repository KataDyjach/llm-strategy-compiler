"""The alternating least squares step, its starts, the rolling window and the stopping rule (protocol pages 2 and 14)."""
import numpy as np
import pytest

from llm_pipeline.stage3_search.evaluator import als, config as C, model, synthetic


def _qw(seed=0, T=40, L=7, K=2, alpha=0.0):
    p = synthetic.panel(seed=seed, n_chars=L - 1, n_factors=K, alpha_scale=alpha)
    Q, W, n = p.managed("cross_sectional_rank", "duration_spread")
    return Q[:T], W[:T], n[:T]


@pytest.mark.parametrize("alpha", [False, True])
@pytest.mark.parametrize("K", [1, 3])
def test_step_equals_the_ipca_package_step(K, alpha):
    ipca = pytest.importorskip("ipca")
    Q, W, n = _qw(alpha=0.5 if alpha else 0.0)
    T, L = Q.shape
    m = ipca.InstrumentedPCA(n_factors=K, intercept=alpha)
    m.metad = {"T": T}; m.n_factors_eff = K + int(alpha); m.PSFcase = alpha; m.has_PSF = False
    G0, _ = als.svd_start(Q, K, alpha)
    if alpha:
        G0[:, K] = np.linspace(-0.1, 0.1, L)                    # a non-zero alpha column to exercise every term
    Gp, Fp = G0.copy(), None
    Gm = G0.copy()
    for _ in range(4):
        Gp, Fp = m._ALS_fit_portfolio(Gp.copy(), Q.T.copy(), np.ascontiguousarray(W.transpose(1, 2, 0)), n,
                                      PSF=np.ones((1, T)) if alpha else None)
        Gm, Fm = als.als_step(Gm, Q, W, n, alpha)
        np.testing.assert_allclose(Gm, Gp, rtol=0, atol=1e-11)
        np.testing.assert_allclose(Fm, Fp, rtol=0, atol=1e-11)


def test_cold_start_is_the_singular_value_start():
    Q, W, n = _qw()
    G0, F0 = als.svd_start(Q, 2, False)
    U, s, Vt = np.linalg.svd(Q.T)
    np.testing.assert_array_equal(G0, U[:, :2]); np.testing.assert_array_equal(F0, np.diag(s[:2]) @ Vt[:2])
    Ga, Fa = als.svd_start(Q, 2, True)
    assert Ga.shape == (Q.shape[1], 3) and (Ga[:, 2] == 0).all() and np.array_equal(Fa, F0)
    f = als.fit(Q, W, n, 2, False)
    assert f.start == "svd" and f.converged and f.iterations >= 1 and f.last_change <= C.ALS_TOL


def test_stopping_rule_and_iteration_cap():
    Q, W, n = _qw()
    f = als.fit(Q, W, n, 2, True, max_iter=2, tol=1e-14)
    assert not f.converged and f.iterations == 2              # never more updates than the limit
    g = als.fit(Q, W, n, 2, True)
    Gn, Fn = als.als_step(g.gamma, Q, W, n, True)             # the rule covers Gamma (alpha column included) AND the factors
    assert g.converged and max(np.abs(Gn - g.gamma).max(), np.abs(Fn - g.factors).max()) <= C.ALS_TOL * 1.5


def test_identification_of_the_fitted_model():
    Q, W, n = _qw(alpha=0.5)
    f = als.fit(Q, W, n, 2, True, tol=1e-12, max_iter=20000)
    Gb, Ga = f.gamma[:, :2], f.gamma[:, 2]
    np.testing.assert_allclose(Gb.T @ Gb, np.eye(2), atol=1e-10)          # orthonormal Gamma_beta
    np.testing.assert_allclose(Gb.T @ Ga, 0, atol=1e-10)                  # alpha column orthogonal to Gamma_beta
    assert (f.factors.mean(axis=1) > 0).all()                             # positive factor means
    FF = f.factors @ f.factors.T
    assert np.abs(FF - np.diag(np.diag(FF))).max() < 1e-8 * np.abs(FF).max()


def test_fit_window_expanding_and_rolling():
    assert model.fit_window(36, "expanding") == (0, 36) and model.fit_window(36, "rolling_60") == (0, 36)
    assert model.fit_window(59, "rolling_60") == (0, 59)                  # grows to 60 ...
    assert model.fit_window(60, "rolling_60") == (0, 60)
    assert model.fit_window(61, "rolling_60") == (1, 61)                  # ... then drops the oldest month
    assert model.fit_window(100, "rolling_60") == (40, 100) and model.fit_window(100, "expanding") == (0, 100)
    with pytest.raises(ValueError):
        model.fit_window(35, "expanding")


def _long_panel():
    cal = C.Calendar(n_init=36, warmup=3, scored=30)                      # 70 months: the 60-month window rolls
    return synthetic.panel(cal, n_bonds=60, n_chars=6, seed=5), cal


def test_rolling_rollover_alignment_and_no_future_returns():
    p, cal = _long_panel()
    path = model.ModelPath(2, "duration_spread", "cross_sectional_rank", "rolling_60", "restricted")
    Q, W, n = p.managed(path.characteristics, path.return_scaling)
    prev, fits = None, {}
    for t in range(36, 66):
        prev = fits[t] = model.fit_month(p, path, t, prev)
        assert prev.factors.shape[1] == min(t, 60) and prev.first == max(0, t - 60)
        assert prev.start == ("svd" if t == 36 else "previous fit")
    # (1) an actual fixed-width rollover: the fit of month 63 equals a fit run directly on months 3..62 from the same start
    f62, f63 = fits[62], fits[63]
    F0 = np.column_stack([f62.factors[:, 1:], f62.factors.mean(axis=1)])  # month 2 dropped, months 3..61 aligned, new month at the mean
    direct = als.fit(Q[3:63], W[3:63], n[3:63], 2, False, f62.gamma, F0)
    np.testing.assert_array_equal(direct.gamma, f63.gamma); np.testing.assert_array_equal(direct.factors, f63.factors)
    # (2) absence of future returns: changing every return from month 63 on leaves the fit of month 63 unchanged
    q = p
    r2 = q.r_exc.copy(); r2[q.offsets[63]:] = r2[q.offsets[63]:] * -3.0 + 0.5
    import dataclasses
    p2 = dataclasses.replace(q, r_exc=r2, _cache={})
    again, prev2 = None, None
    for t in range(36, 64):
        prev2 = model.fit_month(p2, path, t, prev2)
    np.testing.assert_array_equal(prev2.gamma, f63.gamma)
    # (3) a return that left the window has no influence either: month 2 changed, fit of month 63 from the same start unchanged
    Q3 = Q.copy(); Q3[2] += 1.0
    direct3 = als.fit(Q3[3:63], W[3:63], n[3:63], 2, False, f62.gamma, F0)
    np.testing.assert_array_equal(direct3.gamma, f63.gamma)
    # (4) the rolling and the expanding fits differ once the window has rolled, and agree before
    pe = model.ModelPath(2, "duration_spread", "cross_sectional_rank", "expanding", "restricted")
    prev = None
    for t in range(36, 64):
        prev = model.fit_month(p, pe, t, prev)
        if t <= 60:
            np.testing.assert_array_equal(prev.gamma, fits[t].gamma)
    assert np.abs(prev.gamma - f63.gamma).max() > 1e-6


def test_warm_start_needs_the_previous_month():
    p, _ = _long_panel()
    path = model.ModelPath(1, "none", "clipped_z_score", "expanding", "unrestricted")
    f36 = model.fit_month(p, path, 36, None)
    with pytest.raises(ValueError, match="warm start"):
        model.fit_month(p, path, 38, f36)
    f37 = model.fit_month(p, path, 37, f36)
    assert f37.start == "previous fit" and f37.gamma.shape == (p.L, 2) and f37.record()["converged"]


def test_non_convergence_is_a_fit_failure():
    p, _ = _long_panel()
    path = model.ModelPath(2, "duration_spread", "cross_sectional_rank", "expanding", "unrestricted")
    with pytest.raises(als.FitFailed, match="no convergence"):
        model.fit_month(p, path, 36, None, tol=1e-15, max_iter=1)
    with pytest.raises(als.FitFailed):                                    # more factors than instruments: singular
        model.fit_month(p, model.ModelPath(8, "none", "cross_sectional_rank", "expanding", "restricted"), 36, None)


@pytest.mark.parametrize("alpha", [False, True])
def test_stopping_rule_waits_for_the_factors_even_when_gamma_has_stopped(monkeypatch, alpha):
    """Gamma unchanged from the first step, factors still moving for three steps: the fit must go on until both are still."""
    Q, W, n = _qw()
    K = 2
    G0, F0 = als.svd_start(Q, K, alpha)
    calls = {"n": 0}
    def step(G, Q_, W_, n_, a):
        calls["n"] += 1
        return G.copy(), F0 + (1.0 if calls["n"] <= 3 else 0.0) * calls["n"]      # factors change in steps 1 to 4, then stop
    monkeypatch.setattr(als, "als_step", step)
    f = als.fit(Q, W, n, K, alpha, G0, F0)
    assert f.converged and f.iterations == 5 and f.last_change == 0.0            # a Gamma-only rule would stop after one step


def test_a_singular_payoff_system_is_a_fit_failure_not_a_technical_error(monkeypatch):
    p, _ = _long_panel()
    path = model.ModelPath(2, "duration_spread", "cross_sectional_rank", "expanding", "unrestricted")
    def boom(*a, **k):
        raise np.linalg.LinAlgError("Singular matrix")
    monkeypatch.setattr(als, "payoffs", boom)
    with pytest.raises(als.FitFailed, match="payoffs"):
        model.fit_month(p, path, 36, None)


def _moving(n_moving):
    """A stand-in step: Gamma fixed, the factors move for the first n_moving updates and are still afterwards."""
    calls = {"n": 0}
    def step(G, Q_, W_, n_, a):
        calls["n"] += 1
        return G.copy(), np.full((G.shape[1], Q_.shape[0]), float(min(calls["n"], n_moving)))
    return step, calls


@pytest.mark.parametrize("moving,converged,updates", [(1999, True, 2000), (2000, False, 2000), (5, True, 6)])
def test_at_most_2000_updates_and_early_convergence_kept(monkeypatch, moving, converged, updates):
    """The 2,000th update may be the one that finds no change (converged). A fit that would need a 2,001st is not
    converged and has made exactly 2,000 updates. A fit that settles early stops early."""
    Q, W, n = _qw()
    G0, F0 = als.svd_start(Q, 2, False)
    step, calls = _moving(moving)
    monkeypatch.setattr(als, "als_step", step)
    f = als.fit(Q, W, n, 2, False, G0, np.zeros_like(F0))
    assert C.ALS_MAX_ITER == 2000 and (f.converged, f.iterations, calls["n"]) == (converged, updates, updates)


def test_a_fit_that_needs_update_2001_is_a_fit_failure(monkeypatch):
    p, _ = _long_panel()
    step, calls = _moving(2000)
    monkeypatch.setattr(als, "als_step", step)
    with pytest.raises(als.FitFailed, match="no convergence after 2000"):
        model.fit_month(p, model.ModelPath(2, "duration_spread", "cross_sectional_rank", "expanding", "restricted"), 36, None)
    assert calls["n"] == 2000
