"""Unrestricted pricing alpha and the tangency portfolio (protocol page 5)."""
import numpy as np
import pytest

from llm_pipeline.stage3_search.evaluator import als, config as C, model, portfolio as P, synthetic


def _fit(alpha_scale, K=2, tol=1e-13, alpha=True, seed=3):
    p = synthetic.panel(seed=seed, n_chars=6, n_factors=K, alpha_scale=alpha_scale)
    Q, W, n = p.managed("cross_sectional_rank", "duration_spread")
    T = 40
    f = als.fit(Q[:T], W[:T], n[:T], K, alpha, tol=tol, max_iter=50000)
    assert f.converged
    return p, Q[:T], W[:T], n[:T], f


def _bond_level(p, f, K, t):
    """A = (B'B)^-1 B', a = Z Gamma_alpha, y = scaled returns, for month t, from bond-level arrays."""
    Z = p.instruments("cross_sectional_rank")[p.rows(t)]
    y = (p.r_exc / p.divisor("duration_spread"))[p.rows(t)]
    B = Z @ f.gamma[:, :K]
    A = np.linalg.solve(B.T @ B, B.T)
    a = Z @ f.gamma[:, K] if f.gamma.shape[1] > K else np.zeros(len(Z))
    return A, a, y, B


def test_payoff_identity_with_nonzero_alpha():
    """p = A y = f + A a, checked against bond-level arithmetic, on a fixture whose alpha is not zero."""
    K = 2
    p, Q, W, n, f = _fit(alpha_scale=0.05, K=K)
    assert np.abs(f.gamma[:, K]).max() > 1e-3                              # the fitted alpha is not zero
    pay, Ay = als.payoffs(f.gamma, f.factors, Q, W, K, True)
    for t in (0, 17, 39):
        A, a, y, _ = _bond_level(p, f, K, t)
        np.testing.assert_allclose(Ay[:, t], A @ y, atol=1e-12)            # managed-portfolio form of A y
        np.testing.assert_allclose(f.factors[:, t], A @ (y - a), atol=1e-9)  # f = A (y - a) at the converged fit
        np.testing.assert_allclose(pay[:, t], A @ y, atol=1e-9)            # p = A y
        np.testing.assert_allclose(pay[:, t], f.factors[:, t] + A @ a, atol=1e-12)   # p = f + A a
    assert np.abs(pay - f.factors).max() > 1e-4                            # alpha does change what the portfolios earn


def test_zero_alpha_reduction():
    """With the alpha column at zero the payoffs are the factor history itself, and a restricted fit returns it unchanged."""
    K = 2
    p, Q, W, n, f = _fit(alpha_scale=0.0, K=K, alpha=False)
    pay, Ay = als.payoffs(f.gamma, f.factors, Q, W, K, False)
    np.testing.assert_array_equal(pay, f.factors)
    np.testing.assert_allclose(Ay, f.factors, atol=1e-9)
    g = np.column_stack([f.gamma, np.zeros(f.gamma.shape[0])])             # the same Gamma with an explicit zero alpha
    pay0, _ = als.payoffs(g, f.factors, Q, W, K, True)
    np.testing.assert_array_equal(pay0, f.factors)


def test_identity_gap_at_the_production_tolerance_is_recorded():
    p = synthetic.panel(seed=3, n_chars=6, n_factors=2, alpha_scale=0.05)
    mf = model.fit_month(p, model.ModelPath(2, "duration_spread", "cross_sectional_rank", "expanding", "unrestricted"), 40, None)
    assert mf.converged and 0 <= mf.payoff_identity_gap < 50 * C.ALS_TOL and "payoff_identity_gap" in mf.record()


def _book(p, gamma, pay, K, t, mean="full", hist="full", est="sample"):
    m = P.selected_mean(pay, mean)
    S = P.sample_covariance(pay) if est == "sample" else P.ledoit_wolf_covariance(pay)[0]
    v, _ = P.tangency_factor_weights(m, S)
    Z = p.instruments("cross_sectional_rank")[p.rows(t)]
    A_t, _ = P.factor_bond_map(Z @ gamma[:, :K])
    return A_t @ v, v, S


@pytest.mark.parametrize("alpha_scale", [0.0, 0.05])
def test_bond_positions_do_not_depend_on_factor_sign_or_rotation(alpha_scale):
    K = 3
    p, Q, W, n, f = _fit(alpha_scale=alpha_scale, K=K)
    pay, _ = als.payoffs(f.gamma, f.factors, Q, W, K, True)
    w0, v0, S0 = _book(p, f.gamma, pay, K, 40)
    rng = np.random.default_rng(0)
    R, _ = np.linalg.qr(rng.normal(size=(K, K)))                           # an orthogonal rotation of the factor basis
    for M in (np.diag([1.0, -1.0, 1.0]), -np.eye(K), R):
        g = f.gamma.copy(); g[:, :K] = f.gamma[:, :K] @ M                  # B -> B M, f -> M' f
        fr = M.T @ f.factors
        pr, _ = als.payoffs(g, fr, Q, W, K, True)
        np.testing.assert_allclose(pr, M.T @ pay, atol=1e-11)
        w1, v1, S1 = _book(p, g, pr, K, 40)
        np.testing.assert_allclose(w1, w0, rtol=0, atol=1e-10 * np.abs(w0).max())      # the same bond book
        y = (p.r_exc / p.divisor("duration_spread"))[p.rows(39)]
        Z39 = p.instruments("cross_sectional_rank")[p.rows(39)]
        b0 = P.factor_bond_map(Z39 @ f.gamma[:, :K])[0] @ v0; b1 = P.factor_bond_map(Z39 @ g[:, :K])[0] @ v1
        assert abs(b0 @ y - b1 @ y) < 1e-10                                # and the same payoff
        assert abs(v0 @ S0 @ v0 - C.TARGET_VOL ** 2) < 1e-15 and abs(v1 @ S1 @ v1 - C.TARGET_VOL ** 2) < 1e-15


def test_direct_scaling_equals_the_reference_normalisation_when_that_is_defined():
    """Reference: v / sum(v), sign flipped if the predicted mean is negative, then scaled to 1% volatility."""
    rng = np.random.default_rng(1)
    for _ in range(50):
        K = int(rng.integers(2, 7)); H = rng.normal(0.01, 0.05, size=(K, 60))
        m, S = H.mean(axis=1), np.cov(H)
        v, d = P.tangency_factor_weights(m, S)
        w = np.linalg.solve(S, m); tw = w / w.sum()
        if tw @ m < 0:
            tw = -tw
        tw = tw * (0.01 / np.sqrt(tw @ S @ tw))
        np.testing.assert_allclose(v, tw, rtol=0, atol=1e-12)
        assert not d["pinv"] and abs(v @ S @ v - 1e-4) < 1e-16


def test_zero_weight_sum_still_gives_a_portfolio():
    S = np.eye(2) * 0.01
    m = np.array([0.02, -0.02])                                           # S^-1 m sums to zero: the reference rule divides by 0
    v, d = P.tangency_factor_weights(m, S)
    assert abs(d["weight_sum"]) < 1e-15 and abs(v @ S @ v - 1e-4) < 1e-18 and v[0] > 0 > v[1]


def test_singular_covariance_uses_the_pseudoinverse():
    S = np.array([[0.01, 0.01], [0.01, 0.01]])                            # exactly singular
    m = np.array([0.02, 0.02])
    v, d = P.tangency_factor_weights(m, S)
    assert d["pinv"] and abs(v @ S @ v - 1e-4) < 1e-16 and np.allclose(v, v[::-1])
    with pytest.raises(P.PortfolioFailed):                                # the mean lies outside the matrix's range: no risk
        P.tangency_factor_weights(np.array([0.02, -0.02]), S)
    with pytest.raises(P.PortfolioFailed):
        P.tangency_factor_weights(np.array([0.0, 0.0]), np.eye(2))        # zero predicted variance
    with pytest.raises(P.PortfolioFailed):
        P.tangency_factor_weights(np.array([np.nan, 0.01]), np.eye(2))


def test_covariance_rules():
    rng = np.random.default_rng(2)
    H = np.linalg.cholesky(np.array([[4.0, 1.8, 0.5], [1.8, 1.0, 0.2], [0.5, 0.2, 0.25]])) @ rng.normal(size=(3, 50))
    Hc = H - H.mean(axis=1, keepdims=True)                                 # centred on the window's own mean
    np.testing.assert_allclose(P.sample_covariance(H), Hc @ Hc.T / 49, atol=1e-14)        # T - 1 with several factors
    h = H[:1]
    np.testing.assert_allclose(P.sample_covariance(h), [[np.mean((h - h.mean()) ** 2)]], atol=1e-15)   # T with one factor
    lw, delta = P.ledoit_wolf_covariance(H)
    S = Hc @ Hc.T / 50                                                     # starts with T
    target = np.trace(S) / 3 * np.eye(3)                                   # average variance times the identity
    np.testing.assert_allclose(lw, delta * target + (1 - delta) * S, atol=1e-15)
    assert 0 < delta < 1
    recent = H[:, -36:]
    assert not np.allclose(P.sample_covariance(recent), P.sample_covariance(H))


def test_one_factor_estimators_coincide_and_variance_history_changes_leverage():
    rng = np.random.default_rng(4)
    h = np.concatenate([rng.normal(0.01, 0.02, 24), rng.normal(0.01, 0.06, 36)])[None, :]   # recent months more volatile
    np.testing.assert_allclose(P.ledoit_wolf_covariance(h)[0], P.sample_covariance(h), atol=1e-18)
    m = P.selected_mean(h, "full")
    v_full, _ = P.tangency_factor_weights(m, P.sample_covariance(h))
    v_recent, _ = P.tangency_factor_weights(m, P.sample_covariance(h[:, -36:]))
    assert v_full[0] > v_recent[0] > 0                                     # higher recent variance -> smaller position
    np.testing.assert_allclose(v_full[0], 0.01 / np.sqrt(np.var(h)), rtol=1e-12)


def test_selected_mean():
    h = np.arange(120.0).reshape(2, 60)
    full, recent = h.mean(axis=1), h[:, -36:].mean(axis=1)
    np.testing.assert_array_equal(P.selected_mean(h, "full"), full)
    np.testing.assert_array_equal(P.selected_mean(h, "recent_36"), recent)
    np.testing.assert_allclose(P.selected_mean(h, "half_blend"), 0.5 * full + 0.5 * recent)
    wts = np.r_[np.full(24, 0.5 / 60), np.full(36, 0.5 / 60 + 0.5 / 36)]   # page 3: latest 36 months carry 80%
    assert abs(wts[-36:].sum() - 0.8) < 1e-15
    np.testing.assert_allclose(P.selected_mean(h, "half_blend"), h @ wts)
    np.testing.assert_array_equal(P.selected_mean(h[:, :36], "recent_36"), P.selected_mean(h[:, :36], "full"))


def test_spread_forecast_adds_alpha_only_when_unrestricted():
    cal = synthetic.SMALL
    p = synthetic.panel(cal, seed=3, n_chars=6, n_factors=2, alpha_scale=0.6)
    for name in ("restricted", "unrestricted"):
        path = model.ModelPath(1, "duration_spread", "cross_sectional_rank", "expanding", name)
        prev, fits = None, {}
        for t in range(cal.first_book, cal.last_book + 1):
            prev = fits[t] = model.fit_month(p, path, t, prev)
        tg = P.spread_targets(p, fits, path, cal, "full", "one_fifth", "equal", 0)
        f = fits[cal.first_book]; Z = p.instruments(path.characteristics)[p.rows(cal.first_book)]
        factor_part = (Z @ f.gamma[:, :1]) @ f.factors.mean(axis=1)
        sig = factor_part + (Z @ f.gamma[:, 1] if name == "unrestricted" else 0.0)
        lo, hi = P.reference_percentile(sig, 20.0), P.reference_percentile(sig, 80.0)
        np.testing.assert_array_equal(tg[0].scaled > 0, sig >= hi); np.testing.assert_array_equal(tg[0].scaled < 0, sig <= lo)
        if name == "unrestricted":                                        # without the alpha term the legs would differ
            assert not np.array_equal(tg[0].scaled > 0, factor_part >= P.reference_percentile(factor_part, 80.0))


def _fits(p, cal, path):
    prev, fits = None, {}
    for t in range(cal.first_book, cal.last_book + 1):
        prev = fits[t] = model.fit_month(p, path, t, prev)
    return fits


def test_every_tangency_setting_reaches_the_targets_and_the_payoffs_carry_alpha():
    """For each of the 12 combinations of mean history, covariance history and estimator the targets equal a direct
    computation from the fit's PAYOFFS, and the 12 target vectors are all different."""
    cal = synthetic.SMALL
    p = synthetic.panel(cal, seed=3, n_chars=6, n_factors=2, alpha_scale=0.6)
    path = model.ModelPath(2, "duration_spread", "cross_sectional_rank", "expanding", "unrestricted")
    fits = _fits(p, cal, path)
    i = cal.last_book - cal.first_book                                     # a book whose fit has more than 36 months
    t = cal.last_book; f = fits[t]
    assert f.factors.shape[1] > C.RECENT_MONTHS and np.abs(f.payoffs - f.factors).max() > 1e-4
    Z = p.instruments(path.characteristics)[p.rows(t)]
    A_t, _ = P.factor_bond_map(Z @ f.gamma[:, :2])
    seen = []
    for mean in ("full", "half_blend", "recent_36"):
        for hist in ("full", "recent_36"):
            for est in ("sample", "ledoit_wolf"):
                got = P.tangency_targets(p, fits, path, cal, mean, hist, est)[i].scaled
                def direct(history):
                    m = {"full": history.mean(axis=1), "recent_36": history[:, -36:].mean(axis=1),
                         "half_blend": 0.5 * history.mean(axis=1) + 0.5 * history[:, -36:].mean(axis=1)}[mean]
                    win = history if hist == "full" else history[:, -36:]
                    S = np.cov(win) if est == "sample" else P.ledoit_wolf_covariance(win)[0]
                    v = np.linalg.solve(S, m); v = v * 0.01 / np.sqrt(v @ S @ v)
                    return A_t @ v
                np.testing.assert_allclose(got, direct(f.payoffs), rtol=0, atol=1e-12 * np.abs(got).max())
                assert np.abs(got - direct(f.factors)).max() > 1e-6 * np.abs(got).max()      # not the factor history without alpha
                seen.append(got)
    for a in range(len(seen)):
        for b in range(a + 1, len(seen)):
            assert np.abs(seen[a] - seen[b]).max() > 1e-9 * np.abs(seen[a]).max()


def test_spread_factor_mean_setting_reaches_the_forecast():
    cal = synthetic.SMALL
    p = synthetic.panel(cal, seed=3, n_chars=6, n_factors=2, alpha_scale=0.0)
    path = model.ModelPath(2, "duration_spread", "cross_sectional_rank", "expanding", "restricted")
    fits = _fits(p, cal, path)
    i, t = cal.last_book - cal.first_book, cal.last_book
    f = fits[t]; Z = p.instruments(path.characteristics)[p.rows(t)]
    legs = {}
    for mean, m in (("full", f.factors.mean(axis=1)), ("recent_36", f.factors[:, -36:].mean(axis=1)),
                    ("half_blend", 0.5 * f.factors.mean(axis=1) + 0.5 * f.factors[:, -36:].mean(axis=1))):
        sig = (Z @ f.gamma[:, :2]) @ m
        got = P.spread_targets(p, fits, path, cal, mean, "one_third", "equal", 0)[i].scaled
        np.testing.assert_array_equal(got > 0, sig >= P.reference_percentile(sig, 100 - 100 / 3))
        np.testing.assert_array_equal(got < 0, sig <= P.reference_percentile(sig, 100 / 3))
        legs[mean] = sig
    assert np.abs(legs["full"] - legs["recent_36"]).max() > 0 and np.abs(legs["full"] - legs["half_blend"]).max() > 0
