"""
KPP's two bootstrap tests, following Kelly, Pruitt and Su (2019),
"Characteristics are covariances" (KPS), Section 3, and KPP's public code.

Page numbers below are PDF pages of
papers/"CHARACTERISTICS ARE COVARIANCES: A UNIFIED MODEL OF RISK AND RETURN.pdf"
(the printed page number is one lower), read with pdftotext.

WHAT KPP SAY (Kelly, Palhares and Pruitt 2023, papers/kpp_combined.pdf)
  * Table BI, p.2004: "We use a wild-bootstrap following KPS using a
    t-distribution with seven degrees of freedom and 1,000 simulations."
  * Table IX, p.1991: "Table IX reports this square root of this sum", the sum
    being "the sum of squared elements of the l th row of Gamma_beta".

WHAT KPS SAY
  * Data are managed portfolios, not bond-level residuals. PDF p.19: "because
    the objective function can be written in terms of managed portfolios x_t,
    we can resample portfolio residuals rather than resampling stock-level
    residuals." The residual is "the L x 1 vector of managed portfolio
    residuals" d_t.
  * Alpha test statistic, PDF p.19: "W_alpha = Gamma_alpha' Gamma_alpha", and
    "First, we estimate the unrestricted model and retain the estimated
    parameters Gamma_alpha, Gamma_beta, and {f_t}".
  * Bootstrap sample, PDF p.20, equation (12):
    "x_t^b = (Z_t' Z_t) Gamma_beta f_t + d_t^b,  d_t^b = q1^b d_{q2^b}".
    "The variable q2^b is a random time index drawn uniformly from the set of
    all possible dates. In addition, we multiply each residual draw by a
    Student t random variable, q1^b, that has unit variance and five degrees
    of freedom. Then, using this bootstrap sample, we re-estimate the
    unrestricted model". The p-value is "the fraction of bootstrapped W_alpha^b
    statistics that exceed the value of W_alpha from the actual data."
  * Instrument test, PDF p.22 to 23: "We focus on the model in equation (4)
    with alpha fixed at zero"; "W_beta,l = gamma_beta,l' gamma_beta,l";
    the null data use "Gamma_tilde_beta = [gamma_beta,1, ..., gamma_beta,l-1,
    0_{Kx1}, gamma_beta,l+1, ..., gamma_beta,L]" and "x_t^b = Z_t Gamma_tilde_beta
    f_t + d_t^b with the same formulation of d_t^b used in equation (12)"
    (the Z_t there stands for Z_t' Z_t, as in equation (12)); "re-estimate the
    alternative model" and take "the fraction of bootstrapped W_beta,l^b
    statistics that exceed W_beta,l."

CHOICES IMPLEMENTED HERE
  1. Managed portfolios are scaled by the month's bond count:
     x_t = Z_t' r_t / N_t and W_t = Z_t' Z_t / N_t (L x T and L x L x T), as in
     KPP's own code (data/CorpBond_JF_public-1/Table_3.m divides by Nts(t)).
  2. Estimation uses the ipca package (0.6.7), through its portfolio-mode
     entry point InstrumentedPCA._fit_ipca(Q=x, W=W, val_obs=N_t, PSF=...,
     data_type="portfolio"), the same call the package's own bootstrap makes.
     Each ALS step imposes Gamma_beta' Gamma_beta = I, orders the factors,
     gives each factor a positive mean, and makes Gamma_alpha orthogonal to
     Gamma_beta. The package's Gamma step weights month t by N_t, so on these
     inputs it solves the same least squares problem as the bond panel. The
     package's BS_Walpha and BS_Wbeta are NOT used: they draw an unscaled t(5).
  3. Multiplier q1: Student t with 7 degrees of freedom (KPP p.2004), scaled to
     unit variance by sqrt(5/7), one draw per month (not per bond-month).
  4. Residual date q2: a single month drawn uniformly and independently for
     each month t. KPP's Table_3.m line 301 instead draws blocks of 7 months
     ("block = 7"); this file uses single dates, as KPS describe. The alpha
     test can also be run as KPP's code runs it (alpha_mode 'kpp_code',
     _alpha_kpp_code: restricted base fit, 7-month blocks, t not scaled), and
     pipeline.py passes alpha_mode='kpp_code' by default; KPS's text is the
     comparison. The defaults of the functions here are 'kps', so a direct
     caller gets KPS's text unless it asks.
  5. Alpha test: the base fit is the UNRESTRICTED model (intercept), as KPS
     equation (12) says; residuals d_t = x_t - W_t (Gamma_alpha + Gamma_beta f_t);
     the null data drop Gamma_alpha; each draw refits the unrestricted model.
  6. Beta test: the base fit is the RESTRICTED model (no intercept); residuals
     d_t = x_t - W_t Gamma_beta f_t; the null zeroes row l of Gamma_beta with no
     refit; each draw refits the restricted model. The constant column is
     tested like every other column.
  7. p-values in per cent, "exceed" read as strictly greater.
  8. Each refit starts from the estimate on the actual data (a warm start);
     the ALS then runs with the fit settings of item 10.
  9. The reported W for the beta test is the square root of the row's sum of
     squares. KPP's text says Table IX reports that (p.1991), but their code
     prints the square root of the MEAN over the K factors (Table_9.m line 47,
     sqrt(mean(Gamma(jj,:).^2))), which is W / sqrt(K); pipeline.py reports
     both, as Impact and W.
     The test compares sums of squares, and the p-value is the same either way.
 10. Fit settings as KPP's Table_3.m: tolerance 1e-4 and at most 1,000 iterations (lines 100 to 101);
     the loop ends when the largest absolute change over Gamma AND the factors
     is at most the tolerance, with and without an intercept (lines 282 to 284,
     317 to 319, 374 to 376). ipca 0.6.7's own loop looks at Gamma alone when an
     intercept is estimated (ipca.py lines 1015 to 1016), so the class
     _TableThreeStop below runs the loop; the updates are the package's. Where
     Table_3.m starts a fit from the factors of the base fit (lines 278, 314),
     the same start is passed; it enters the first stopping check only.

Self-test:  python3 reference_pipeline/kpp_bootstrap.py
Tests:      python3 -m pytest tests/test_kpp_bootstrap_kps.py -q
"""
from __future__ import annotations

import time as _time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from ipca import InstrumentedPCA

T_DF = 7          # KPP Appendix B: "a t-distribution with seven degrees of freedom"
N_SIM = 1000      # KPP Appendix B: "1,000 simulations"
T_SCALE = np.sqrt((T_DF - 2.0) / T_DF)   # Var[t_v] = v/(v-2), so this gives unit variance
MAX_RETRY = 20    # redraws allowed for one bootstrap sample if a refit is singular


def _wild_draw(rng: np.random.Generator, n: int) -> np.ndarray:
    """Unit-variance Student t(7) multipliers, as KPP specify."""
    return rng.standard_t(T_DF, size=n) * T_SCALE


# ---------------------------------------------------------------------------
# Managed portfolios and the ipca fit on them
# ---------------------------------------------------------------------------

def managed_portfolios(Z, r, periods):
    """
    Build x_t = Z_t' r_t / N_t (L, T), W_t = Z_t' Z_t / N_t (L, L, T) and N_t (T,)
    from the bond panel. Months are the sorted unique values of `periods`.
    """
    Z = np.asarray(Z, float)
    r = np.asarray(r, float)
    periods = np.asarray(periods)
    if not (np.isfinite(Z).all() and np.isfinite(r).all()):
        raise ValueError("Z and r must be finite")
    dates, inv = np.unique(periods, return_inverse=True)
    T, L = len(dates), Z.shape[1]
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(T + 1))
    Q = np.empty((L, T))
    W = np.empty((L, L, T))
    n_t = np.empty(T)
    for t in range(T):
        rows = order[bounds[t]:bounds[t + 1]]
        z = Z[rows]
        n_t[t] = len(rows)
        Q[:, t] = z.T @ r[rows] / n_t[t]
        W[:, :, t] = z.T @ z / n_t[t]
    return Q, W, n_t


BOOT_ALS_TOL = 1e-4        # Table_3.m line 101: "Tolerance = 1e-4;"
BOOT_ALS_MAX_ITER = 1000   # Table_3.m line 100: "MaxIterations = 1000;"


class _TableThreeStop(InstrumentedPCA):
    """
    ipca 0.6.7's portfolio-mode loop (ipca.py lines 994 to 1033) with the stopping
    rule of KPP's Table_3.m: the loop ends when the largest absolute change over
    Gamma and the factors is at most the tolerance. The package applies this rule
    without an intercept and looks at Gamma alone with one (ipca.py lines 1015 to
    1016); Table_3.m lines 284 and 319 look at both in every fit. As in both, the
    loop runs while the count of updates is <= max_iter, so at most max_iter + 1
    updates. Each update is the package's own (_ALS_fit_portfolio).

    The factors of the starting point enter the first stopping check only. If no
    factor start is given, or its shape is not that of the updated factors (the
    package's SVD start with an intercept has one row more), the first check looks
    at Gamma alone; every later check looks at both.
    """

    def _fit_ipca(self, X=None, y=None, indices=None, PSF=None, Q=None, W=None,
                  val_obs=None, Gamma=None, Factors=None, quiet=False,
                  data_type="portfolio", **kwargs):
        if data_type != "portfolio":
            raise ValueError("the bootstrap fits managed portfolios only")
        if Gamma is None:   # the package's start, ipca.py lines 996 to 1000
            Gamma_Old, s, v = np.linalg.svd(Q)
            Gamma_Old = Gamma_Old[:, :self.n_factors_eff]
            Factor_Old = np.diag(s[:self.n_factors_eff]).dot(v[:self.n_factors_eff, :])
        else:
            Gamma_Old = np.array(Gamma, dtype=float)
            Factor_Old = None if Factors is None else np.array(Factors, dtype=float)
        tol_current, it = 1.0, 0
        while (it <= self.max_iter) and (tol_current > self.iter_tol):
            Gamma_New, Factor_New = self._ALS_fit_portfolio(Gamma_Old, Q, W, val_obs,
                                                            PSF=PSF, **kwargs)
            tol_current = float(np.max(np.abs(Gamma_New - Gamma_Old)))
            if Factor_Old is not None and np.shape(Factor_Old) == np.shape(Factor_New):
                tol_current = max(tol_current, float(np.max(np.abs(Factor_New - Factor_Old))))
            Factor_Old, Gamma_Old = Factor_New, Gamma_New
            it += 1
        self.n_updates_ = it
        return Gamma_New, Factor_New


def _model(K, intercept, T, iter_tol=BOOT_ALS_TOL, max_iter=BOOT_ALS_MAX_ITER):
    """A model object set up for the portfolio-mode ALS, with the fit settings of Table_3.m."""
    m = _TableThreeStop(n_factors=K, intercept=intercept, iter_tol=iter_tol,
                        max_iter=max_iter)
    # the attributes fit() would set and _fit_ipca / _ALS_fit_portfolio read
    m.metad = {"T": T}
    m.n_factors_eff = K + int(intercept)
    m.PSFcase = bool(intercept)
    m.has_PSF = False
    return m


def fit_portfolios(Q, W, n_t, K, intercept, Gamma0=None, model=None, Factors0=None):
    """
    Fit IPCA on managed portfolios with ipca 0.6.7's portfolio-mode ALS.

    Returns (Gamma_beta (L, K), Gamma_alpha (L,), factors (K, T)). Gamma_alpha
    is zeros when intercept is False. Gamma0, if given, is the starting value,
    shape (L, K) or (L, K + 1) with the intercept. Factors0 (K, T), if given with
    Gamma0, is the factor start; it enters the first stopping check only.
    """
    T = Q.shape[1]
    if model is None:
        model = _model(K, intercept, T)
    psf = np.ones((1, T)) if intercept else None
    G, F = model._fit_ipca(Q=Q, W=W, val_obs=n_t, PSF=psf,
                           Gamma=None if Gamma0 is None else np.array(Gamma0),
                           Factors=None if (Gamma0 is None or Factors0 is None) else np.array(Factors0),
                           quiet=True, data_type="portfolio")
    G = np.asarray(G, float)
    Gb = G[:, :K].copy()
    Ga = G[:, K].copy() if intercept else np.zeros(G.shape[0])
    return Gb, Ga, np.asarray(F, float)[:K]


def _w_times(W, v):
    """W_t v_t for every month: W (L, L, T), v (L, T) -> (L, T)."""
    return np.einsum("ijt,jt->it", W, v)


def _resample(rng, base, d):
    """One bootstrap sample: base_t + q1_t * d_{q2_t}, q2_t uniform over months."""
    T = d.shape[1]
    q2 = rng.integers(0, T, size=T)
    q1 = _wild_draw(rng, T)
    return base + d[:, q2] * q1


def _refit(rng, base, d, W, n_t, K, intercept, Gamma0, model, Factors0=None):
    """Draw a sample and refit it, redrawing if the refit is singular."""
    for _ in range(MAX_RETRY):
        Xb = _resample(rng, base, d)
        try:
            return fit_portfolios(Xb, W, n_t, K, intercept, Gamma0, model, Factors0)
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError(f"{MAX_RETRY} singular refits in a row")


# ---------------------------------------------------------------------------
# The two tests
# ---------------------------------------------------------------------------

def bootstrap_alpha(Z, r, periods, K, n_sim=N_SIM, seed=0, verbose=True):
    """
    KPP Appendix B, Table BI; KPS Section 3.1. Returns
    (p_value_pct, W_alpha_data, W_alpha_draws (n_sim,)).

      1. managed portfolios x_t, W_t from the panel
      2. fit the UNRESTRICTED model; W_alpha = Gamma_alpha' Gamma_alpha
      3. d_t = x_t - W_t (Gamma_alpha + Gamma_beta f_t)
      4. each draw: x_t^b = W_t Gamma_beta f_t + q1 d_{q2}; refit unrestricted
      5. p = 100 x share of draws with W_alpha^b strictly greater than W_alpha
    """
    Q, W, n_t = managed_portfolios(Z, r, periods)
    return _alpha_from_portfolios(Q, W, n_t, K, n_sim, seed, verbose)


def _alpha_from_portfolios(Q, W, n_t, K, n_sim, seed, verbose):
    """Steps 2 to 5 of bootstrap_alpha, on managed portfolios already built."""
    rng = np.random.default_rng(seed)
    T = Q.shape[1]
    model = _model(K, True, T)
    Gb, Ga, F = fit_portfolios(Q, W, n_t, K, True, model=model)
    w_data = float(Ga @ Ga)
    beta_part = _w_times(W, Gb @ F)                       # W_t Gamma_beta f_t
    d = Q - beta_part - _w_times(W, np.repeat(Ga[:, None], T, axis=1))
    G0 = np.column_stack([Gb, Ga])

    w_sim = np.empty(n_sim)
    t0 = _time.time()
    for b in range(n_sim):
        _, Ga_b, _ = _refit(rng, beta_part, d, W, n_t, K, True, G0, model)
        w_sim[b] = float(Ga_b @ Ga_b)
        if verbose and ((b + 1) % 25 == 0 or b + 1 == n_sim):
            el = _time.time() - t0
            print(f"      alpha bootstrap {b+1:>4}/{n_sim}  {el:6.1f}s elapsed, "
                  f"{el/(b+1)*n_sim/60:5.1f} min total", flush=True)
    p = 100.0 * float(np.mean(w_sim > w_data))
    return p, w_data, w_sim


def bootstrap_gamma_beta(Z, r, periods, K, char_names, n_sim=N_SIM, seed=0,
                         verbose=True):
    """
    KPP Table IX; KPS Section 3.3. One p-value per characteristic for the null
    that its row of Gamma_beta is zero across all K factors.

      1. fit the RESTRICTED model (no intercept); W_l = sum of squares of row l
      2. d_t = x_t - W_t Gamma_beta f_t
      3. for each l: Gamma_tilde = Gamma_beta with row l set to zero (no refit);
         each draw x_t^b = W_t Gamma_tilde f_t + q1 d_{q2}; refit restricted;
         record W_l^b
      4. p = 100 x share of draws with W_l^b strictly greater than W_l

    Returns a list of (name, W_reported, p_value_pct), sorted by W descending.
    W_reported is the square root of the row's sum of squares; KPP's and Kelly
    and Pruitt's printed Impact is W_reported / sqrt(K) (Table_9.m line 47). The
    p-value is unchanged by either transformation.
    Each characteristic has its own random stream, seeded by (seed, l), so a
    p-value does not depend on which other characteristics were tested.
    """
    Q, W, n_t = managed_portfolios(Z, r, periods)
    _, rows = _run_tests(Q, W, n_t, K, char_names, n_sim, seed, 1, verbose,
                         with_alpha=False)
    return rows


def _restricted_fit(Q, W, n_t, K):
    """Step 1 and 2 of bootstrap_gamma_beta: Gamma_beta, factors and d_t."""
    Gb, _, F = fit_portfolios(Q, W, n_t, K, False, model=_model(K, False, Q.shape[1]))
    return Gb, F, Q - _w_times(W, Gb @ F)


def _gamma_one(Q, W, n_t, K, Gb, F, d, l, seed, n_sim):
    """Steps 3 and 4 of bootstrap_gamma_beta for characteristic l.
    Returns (l, W_reported, p_value_pct). The random stream is seeded by (seed, l)."""
    rng = np.random.default_rng([seed, l])
    model = _model(K, False, Q.shape[1])
    w_data = float(Gb[l] @ Gb[l])
    G_null = Gb.copy()
    G_null[l, :] = 0.0
    base = _w_times(W, G_null @ F)
    w_sim = np.empty(n_sim)
    for b in range(n_sim):
        G_b, _, _ = _refit(rng, base, d, W, n_t, K, False, Gb, model, F)   # Table_3.m lines 369 to 370: start Gamma, Factor
        w_sim[b] = float(G_b[l] @ G_b[l])
    # the draws are returned too (fourth element), so they can be saved and plotted
    return l, float(np.sqrt(w_data)), 100.0 * float(np.mean(w_sim > w_data)), w_sim


def _blocks(rng, T, block=7):
    """KPP's Table_3.m lines 300-308: block starts drawn uniformly, each followed by block-1 months, cut at the
    last month, concatenated and trimmed to T. 0-based here (MATLAB's unidrnd(T) is 1..T)."""
    idx = []
    while len(idx) < T:
        s = int(rng.integers(0, T))
        idx.extend(range(s, min(s + block, T)))
    return np.asarray(idx[:T])


def _alpha_kpp_code(Q, W, n_t, K, n_sim, seed, verbose=False):
    """
    The alpha test as KPP's public code runs it (Table_3.m lines 276-331):
      restricted fit (Gamma, f) -> XFITS_total = W_t Gamma f_t                       (line 187)
      unrestricted fit started from [Gamma 0], f -> Gamma_alpha, residuals RESID      (lines 277-296)
      draw: X_b = XFITS_total + RESID(:, blocks of 7) .* t(7), one draw per month, NOT scaled (lines 300-311)
      refit unrestricted from [Gamma 0], f; record sum(G_b(:,end).^2)                 (lines 313-324)
      p = 100 x share of draws with that sum strictly above the data's                 (line 331)
    Returns (p_value_pct, W_alpha_data, draws).
    """
    rng = np.random.default_rng(seed)
    T = Q.shape[1]
    Gr, _, Fr = fit_portfolios(Q, W, n_t, K, False, model=_model(K, False, T))
    xfits_total = _w_times(W, Gr @ Fr)
    m_u = _model(K, True, T)
    G0 = np.column_stack([Gr, np.zeros(Gr.shape[0])])
    Gb_u, Ga_u, F_u = fit_portfolios(Q, W, n_t, K, True, G0, m_u, Fr)   # Table_3.m lines 277 to 278: [Gamma 0], F_Old = Factor
    resid = Q - _w_times(W, Gb_u @ F_u + Ga_u[:, None])
    w_data = float(Ga_u @ Ga_u)
    w_sim = np.empty(n_sim)
    for b in range(n_sim):
        for _ in range(MAX_RETRY):
            Xb = xfits_total + resid[:, _blocks(rng, T)] * rng.standard_t(T_DF, size=T)
            try:
                _, Ga_b, _ = fit_portfolios(Xb, W, n_t, K, True, G0, m_u, Fr)   # Table_3.m lines 313 to 314
                break
            except np.linalg.LinAlgError:
                continue
        else:
            raise np.linalg.LinAlgError(f"{MAX_RETRY} singular refits in a row")
        w_sim[b] = float(Ga_b @ Ga_b)
        if verbose and ((b + 1) % 50 == 0 or b + 1 == n_sim):
            print(f"      alpha bootstrap (KPP code settings) {b+1:>4}/{n_sim}", flush=True)
    return 100.0 * float(np.mean(w_sim > w_data)), w_data, w_sim


def _alpha_job(Q, W, n_t, K, n_sim, seed, alpha_mode="kps"):
    """(p, W, draws) of the alpha test; alpha_mode 'kps' (KPS's text; the comparison) or
    'kpp_code' (KPP's Table_3.m; the setting pipeline.py uses)."""
    if alpha_mode == "kpp_code":
        return _alpha_kpp_code(Q, W, n_t, K, n_sim, seed)
    return _alpha_from_portfolios(Q, W, n_t, K, n_sim, seed, verbose=False)


def _run_tests(Q, W, n_t, K, char_names, n_sim, seed, n_jobs, verbose, with_alpha=True,
               alpha_mode="kps", with_gamma=True, draws_out=None):
    """
    The alpha test (if with_alpha) and the per-characteristic tests, on n_jobs processes.
    Every test has its own random stream, so the numbers do not depend on
    n_jobs or on the order in which tests finish. Each test is printed when it finishes.
    Returns ((p, W) or None, rows sorted by W descending).
    alpha_mode picks the alpha test ('kps' default, 'kpp_code' as KPP's code runs it); with_gamma=False
    skips the characteristic tests; a dict passed as draws_out receives every test's data statistic and draws.
    """
    L = Q.shape[0]
    if len(char_names) != L:
        raise ValueError(f"{len(char_names)} names for {L} columns of Z")
    Gb, F, d = _restricted_fit(Q, W, n_t, K)
    t0 = _time.time()
    alpha, res = None, {}

    def report(kind, payload):
        el = _time.time() - t0
        if not verbose:
            return
        if kind == "alpha":
            print(f"      done: alpha test  W = {payload[1]:.4e}  p = {payload[0]:.1f} per cent"
                  f"  ({el:7.1f}s elapsed)", flush=True)
        else:
            l, wv, pv = payload
            print(f"      done: {len(res):>2}/{L}  {char_names[l]:<22} W = {wv:.4e}  p = {pv:5.1f}"
                  f"  ({el:7.1f}s elapsed, {el/len(res)*L/60:6.1f} min total, rough)",
                  flush=True)

    def keep(kind, out):
        if draws_out is None:
            return
        if kind == "alpha":
            draws_out["alpha"] = (float(out[1]), np.asarray(out[2]))
        else:
            draws_out[char_names[out[0]]] = (float(out[1]) ** 2, np.asarray(out[3]))

    if n_jobs <= 1:
        if with_alpha:
            out = _alpha_job(Q, W, n_t, K, n_sim, seed, alpha_mode)
            alpha = out[:2]
            keep("alpha", out)
            report("alpha", alpha)
        for l in (range(L) if with_gamma else []):
            out = _gamma_one(Q, W, n_t, K, Gb, F, d, l, seed, n_sim)
            res[l] = out[:3]
            keep("gamma", out)
            report("gamma", out[:3])
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futs = {}
            if with_alpha:
                futs[ex.submit(_alpha_job, Q, W, n_t, K, n_sim, seed, alpha_mode)] = "alpha"
            for l in (range(L) if with_gamma else []):
                futs[ex.submit(_gamma_one, Q, W, n_t, K, Gb, F, d, l, seed, n_sim)] = "gamma"
            for f in as_completed(futs):
                out = f.result()
                if futs[f] == "alpha":
                    alpha = out[:2]
                    keep("alpha", out)
                    report("alpha", alpha)
                else:
                    res[out[0]] = out[:3]
                    keep("gamma", out)
                    report("gamma", out[:3])
    rows = [(char_names[l], res[l][1], res[l][2]) for l in sorted(res)]
    return alpha, sorted(rows, key=lambda x: -x[1])


def bootstrap_both(Z, r, periods, K, char_names, n_sim=N_SIM, seed=0, n_jobs=1,
                   verbose=True, alpha_mode="kps", with_gamma=True, draws_out=None):
    """
    Both tests in one call, on n_jobs processes. Same numbers as
    bootstrap_alpha(...) and bootstrap_gamma_beta(...) with the same seed.
    Returns (alpha_p_value_pct, W_alpha_data, rows).
    """
    Q, W, n_t = managed_portfolios(Z, r, periods)
    (p, w), rows = _run_tests(Q, W, n_t, K, char_names, n_sim, seed, n_jobs, verbose,
                              alpha_mode=alpha_mode, with_gamma=with_gamma, draws_out=draws_out)
    return p, w, rows


def _self_test() -> None:
    rng = np.random.default_rng(1)
    T, N, L, K = 60, 150, 5, 2
    periods = np.repeat(np.arange(T), N)
    Z = np.column_stack([rng.normal(size=(T * N, L - 1)), np.ones(T * N)])
    Gtrue = rng.normal(size=(L, K))
    Ftrue = rng.normal(size=(T, K)) * 0.05 + 0.02
    eps = rng.normal(scale=0.05, size=T * N)
    r = np.einsum("nk,nk->n", Z @ Gtrue, Ftrue[periods]) + eps
    Q, W, n_t = managed_portfolios(Z, r, periods)
    Gb, _, _ = fit_portfolios(Q, W, n_t, K, False)
    err = np.max(np.abs(Gb.T @ Gb - np.eye(K)))
    print(f"  [1/3] Gamma_beta' Gamma_beta = I, largest error {err:.1e}")
    p, wd, _ = bootstrap_alpha(Z, r, periods, K, n_sim=50, seed=2, verbose=False)
    print(f"  [2/3] no alpha in the data: p = {p:.1f} per cent, W = {wd:.2e}")
    r2 = r + Z @ np.array([0.0, 0.0, 0.0, 0.03, 0.0])
    p2, wd2, _ = bootstrap_alpha(Z, r2, periods, K, n_sim=50, seed=3, verbose=False)
    print(f"  [3/3] alpha injected: p = {p2:.1f} per cent, W = {wd2:.2e}")


if __name__ == "__main__":
    _self_test()
