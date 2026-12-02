"""The reference pipeline follows KPP's public MATLAB code (data/CorpBond_JF_public-1/) exactly, for both oracles, apart
from the cost base, which stays the scaled weights because of the data differences.

Each test checks a default against a hand-computed case or against a line-by-line Python transcription of
the MATLAB lines it cites (the transcriptions are below, marked MATLAB). Items:
 1 smoothing of both portfolios (Table_8.m), smoothing base switch; 2 exit rule (Table_8.m lines 50, 57-63, 74-80);
 3 gross Sharpe divisor N (sharpe.m line 31), net denominator divisor N-1 (JF2_turnover_calcs.m line 44);
 4 tangency gross months (Table_4.m line 203; JF2_report_results.m line 19);
 5 net timing (JF2_turnover_calcs.m lines 7, 29, 43-48); 6 relative pricing error (alphanorm.m lines 15-29);
 7 ALS settings and warm start (Table_4.m lines 66-67, 163-185); 8 no ridge (tanptfnext.m line 10);
 C5 the scaled-weight smoothing turnover is eq. 13 (JF2_turnover_calcs.m lines 29-30, 39-42), not raw / 2.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from reference_pipeline import kpp_metrics                                # noqa: E402
from reference_pipeline import utils as U                                 # noqa: E402
from reference_pipeline.utils import (annualised_net_sharpe, annualised_sharpe, kpp_forward_costs,  # noqa: E402
                                      kpp_smooth_books, tangency_weights, TC_ONE_WAY)

pytest.importorskip("ipca")
import reference_pipeline.pipeline as P                                   # noqa: E402

TC = TC_ONE_WAY
SRC = (ROOT / "reference_pipeline" / "pipeline.py").read_text(encoding="utf-8")


# =============================================================== MATLAB transcriptions (0-based indices)
def matlab_sharpe(x):
    """sharpe.m lines 29 to 35 with Cash = 0: nanmean / nanstd(x, 1); NaN when max == min."""
    x = np.asarray(x, float)
    if np.nanmax(x) == np.nanmin(x):
        return np.nan
    return np.nanmean(x) / np.nanstd(x)          # numpy's nanstd default ddof 0 = MATLAB nanstd(x, 1)


def matlab_turnover_calcs(Wgt, LOC, R, tcost=TC):
    """JF2_turnover_calcs.m lines 7 to 48 for one portfolio, with mult = 1 (Wgt already on the cost base).
    Wgt: N x T weights (NaN = no weight); LOC: N x T cross-section; R: length-T portfolio return."""
    N, T = Wgt.shape
    absdeltaw = np.full(T, np.nan)
    abssum = np.full(T, np.nan)
    for t in range(T - 1):                                   # line 7: for t = 1:T-1
        if LOC[:, t].sum() == 0:                             # lines 8 to 10
            continue
        loc = LOC[:, t] | LOC[:, t + 1]                      # line 11
        wgt = Wgt[loc][:, t:t + 2].copy()                    # line 12
        wgt[np.isnan(wgt)] = 0                               # line 28
        absdeltaw[t] = np.abs(wgt[:, 1] - wgt[:, 0]).sum()   # line 29
        abssum[t] = np.abs(wgt[:, 0]).sum()                  # line 30
    keep = np.isfinite(absdeltaw + abssum + R)               # lines 33 to 34
    turnover = np.nanmean(absdeltaw[keep] / abssum[keep])    # lines 39 to 42
    net_sr = np.sqrt(12) * np.mean(R[keep] - absdeltaw[keep] * tcost) / np.std(R[keep], ddof=1)   # lines 43 to 48
    return {"turnover": turnover, "net_sr": net_sr, "absdeltaw": absdeltaw, "keep": keep}


def matlab_ewma(Wt, RET, gammas):
    """Table_8.m lines 42 to 82 for one portfolio: Wt is N x T (NaN outside the cross-section), RET N x T."""
    N, T = Wt.shape
    G = np.asarray(gammas, float)
    E = np.full((N, len(G), T), np.nan)
    ptf = np.full((len(G), T), np.nan)
    usable = 0
    for t in range(1, T):                                    # line 48: for t=2:T
        loc = ~np.isnan(Wt[:, t - 1]) | ~np.isnan(Wt[:, t])  # line 50 / 67
        if loc.sum() > 0:
            usable += 1
        if usable == 1:                                      # lines 54 to 55
            E[:, :, t] = np.repeat(Wt[:, t][:, None], len(G), axis=1)
        elif usable > 1:                                     # lines 56 to 59
            wt0 = E[loc, :, t - 1].copy()
            wt0[np.isnan(wt0)] = 0
            E[loc, :, t] = wt0 * G + Wt[loc, t][:, None] * (1 - G)
        if usable >= 1:                                      # lines 61 to 64
            l2 = np.isfinite(E[:, 0, t])
            ptf[:, t] = E[l2, :, t].T @ RET[l2, t]
    return E, ptf


def _panel(seed=0, N=14, T=9, p_out=0.25):
    """A small panel: column 0 is a training month (no weights); bonds leave and re-enter the cross-section."""
    rng = np.random.default_rng(seed)
    LOC = rng.random((N, T)) > p_out
    LOC[:, 0] = False
    RET = np.where(LOC, rng.normal(0.004, 0.02, (N, T)), np.nan)          # scaled returns
    DTS = np.where(LOC, np.maximum(rng.lognormal(-0.8, 0.6, (N, T)), 0.25), np.nan)
    EXP = np.where(LOC, rng.normal(size=(N, T)), np.nan)                  # expected returns (the sort signal)
    return LOC, RET, DTS, EXP


def _spread_targets(LOC, EXP):
    """Table_4.m lines 302 to 315: 0 on the cross-section, -1/n_short and +1/n_long on the legs, NaN elsewhere."""
    N, T = LOC.shape
    Wt = np.full((N, T), np.nan)
    for t in range(1, T):
        g = pd.DataFrame({"expected": EXP[LOC[:, t], t], "cusip": np.flatnonzero(LOC[:, t])})
        w = P.ls_weights(g)
        Wt[LOC[:, t], t] = 0.0
        Wt[w.index.to_numpy(dtype=int), t] = w.to_numpy()
    return Wt


def _tangency_targets(LOC, seed=1):
    """Table_4.m line 209: a weight on every bond of the month's cross-section, NaN elsewhere."""
    rng = np.random.default_rng(seed)
    return np.where(LOC, rng.normal(0, 0.3, LOC.shape), np.nan)


def _to_dicts(Wt, LOC, RET, DTS, legs_only):
    months = list(range(1, Wt.shape[1]))
    raw_w, real, den = {}, {}, {}
    for t in months:
        cs = np.flatnonzero(LOC[:, t])
        w = pd.Series(Wt[cs, t], index=cs)
        raw_w[t] = w[w != 0.0] if legs_only else w
        real[t] = pd.Series(RET[cs, t], index=cs)
        den[t] = pd.Series(DTS[cs, t], index=cs)
    return months, raw_w, real, den


# =============================================================== item 3: Sharpe divisors
def test_gross_sharpe_divides_by_n_as_sharpe_m():
    x = np.array([0.01, 0.02, 0.03, -0.005])
    assert annualised_sharpe(x) == pytest.approx(np.sqrt(12) * matlab_sharpe(x))
    assert annualised_sharpe(x) == pytest.approx(np.sqrt(12) * x.mean() / x.std(ddof=0))
    assert annualised_sharpe(x, ddof=1) == pytest.approx(np.sqrt(12) * x.mean() / x.std(ddof=1))
    assert np.isnan(annualised_sharpe(np.array([0.01, 0.01, 0.01])))   # sharpe.m lines 32 to 33
    assert U.SHARPE_DDOF == 0 and P.SHARPE_DDOF_GROSS == 0


def test_net_sharpe_keeps_the_code_denominator_divisor_n_minus_1():
    """JF2_turnover_calcs.m line 44: std(Portfolio(loc)), MATLAB's std has divisor N - 1."""
    net, gross = np.array([0.01, 0.02, 0.0]), np.array([0.012, 0.025, 0.004])
    assert annualised_net_sharpe(net, gross) == pytest.approx(np.sqrt(12) * net.mean() / gross.std(ddof=1))


# =============================================================== item 5: net timing
def test_net_timing_by_hand():
    """Three months. Book 1: A +1, B -1. Books 2 and 3: A +1, C -1. Gross 0.01, 0.02, 0.04.
    Trade 1 to 2: B sold (1) and C bought (1) = 2; trade 2 to 3: 0. Gross book 2 each month.
    Month 1 net = 0.01 - 2 tc; month 2 net = 0.02 - 0; month 3 has no trade after it: no net return.
    The first book's build is never charged. Turnover (eq. 13) = mean(2/2, 0/2) = 0.5."""
    b1 = pd.Series({"A": 1.0, "B": -1.0})
    b2 = pd.Series({"A": 1.0, "C": -1.0})
    out = kpp_forward_costs([b1, b2, b2.copy()], [0.01, 0.02, 0.04], TC)
    assert np.allclose(out["absdeltaw"], [2.0, 0.0])
    assert np.allclose(out["net"], [0.01 - 2 * TC, 0.02])
    assert out["turnover_mean"] == pytest.approx(0.5)
    assert out["net_sharpe"] == pytest.approx(np.sqrt(12) * np.mean([0.01 - 2 * TC, 0.02]) / np.std([0.01, 0.02], ddof=1))
    assert out["n_months"] == 2


def test_net_timing_matches_the_matlab_loop_on_a_panel():
    LOC, RET, DTS, EXP = _panel(seed=4)
    Wt = _spread_targets(LOC, EXP)
    R = np.array([np.nansum(np.where(np.isnan(Wt[:, t]), 0, Wt[:, t]) * np.nan_to_num(RET[:, t]))
                  if t else np.nan for t in range(Wt.shape[1])])
    books = [pd.Series(Wt[LOC[:, t], t], index=np.flatnonzero(LOC[:, t])) for t in range(1, Wt.shape[1])]
    books = [b[b != 0] for b in books]
    mine = kpp_forward_costs(books, R[1:], TC)
    ref = matlab_turnover_calcs(Wt, LOC, R)
    assert mine["net_sharpe"] == pytest.approx(ref["net_sr"])
    assert mine["turnover_mean"] == pytest.approx(ref["turnover"])
    assert np.allclose(mine["absdeltaw"], ref["absdeltaw"][1:-1])


def test_pipeline_default_timing_is_the_code_and_old_timing_is_kept():
    assert P.NET_TIMING == "kpp"
    b = [pd.Series({"A": 1.0, "B": -1.0}), pd.Series({"A": 1.0, "C": -1.0})]
    old = P.strategy_costs(b, [0.01, 0.02], TC, "eq13", "into_month")
    assert np.allclose(old["net"], [0.01 - 2 * TC, 0.02 - 2 * TC])     # the build charged, the trade into month 2
    new = P.strategy_costs(b, [0.01, 0.02], TC, "eq13")
    assert np.allclose(new["net"], [0.01 - 2 * TC])


# =============================================================== items 1, 2: smoothing of both portfolios, exit rule
def test_exit_rule_by_hand():
    """gamma 0.5. Month 1: A +1, B -1. Month 2: B has left the cross-section, C is short.
    liquidate (the code): A = 1, B sold (no weight), C = -0.5. carry (the alternative): B keeps -0.5."""
    t1, t2 = pd.Series({"A": 1.0, "B": -1.0}), pd.Series({"A": 1.0, "C": -1.0})
    liq = kpp_smooth_books([t1, t2], [["A", "B"], ["A", "C"]], 0.5)
    assert liq[1].to_dict() == pytest.approx({"A": 1.0, "C": -0.5})
    car = kpp_smooth_books([t1, t2], [["A", "B"], ["A", "C"]], 0.5, "carry")
    assert car[1].to_dict() == pytest.approx({"A": 1.0, "B": -0.5, "C": -0.5})
    assert P.SMOOTH_EXIT_RULE == "liquidate"
    # the sale is charged: trade 1 to 2 under liquidate = |0| + |0 - (-1)| + |-0.5| = 1.5
    assert kpp_forward_costs(liq, [0.0, 0.0])["absdeltaw"][0] == pytest.approx(1.5)


@pytest.mark.parametrize("which", ["spread", "tangency"])
@pytest.mark.parametrize("gamma", [0.0, 0.3, 0.7])
def test_smoothing_matches_table_8_scaled_base(which, gamma):
    """run_gamma (defaults: liquidate, code timing, scaled base, eq. 13) against the Table_8.m and
    JF2_turnover_calcs.m transcriptions, the weights and returns both scaled (mult = 1)."""
    LOC, RET, DTS, EXP = _panel(seed=11)
    Wt = _spread_targets(LOC, EXP) if which == "spread" else _tangency_targets(LOC)
    E, ptf = matlab_ewma(Wt, RET, [gamma])
    ref = matlab_turnover_calcs(E[:, 0, :], LOC, ptf[0])
    months, raw_w, real, den = _to_dicts(Wt, LOC, RET, DTS, legs_only=(which == "spread"))
    r = P.run_gamma(months, raw_w, real, den, gamma)
    assert r["exit_rule"] == "liquidate" and r["smooth_base"] == "scaled" and r["net_timing"] == "kpp"
    assert r["gross_sharpe"] == pytest.approx(np.sqrt(12) * matlab_sharpe(ptf[0, 1:]))
    assert r["net_sharpe_scaled_weights"] == pytest.approx(ref["net_sr"])
    assert r["turnover_kpp_scaled_weights"] == pytest.approx(ref["turnover"])


@pytest.mark.parametrize("which", ["spread", "tangency"])
def test_smoothing_matches_table_8_dollar_base(which):
    """--smooth-base dollar: Table_8.m lines 31 to 40, weights times 1./DTS, return EXCESS_RETURN = RET .* DTS;
    the dollar-position fields equal the code's net Sharpe and turnover."""
    gamma = 0.4
    LOC, RET, DTS, EXP = _panel(seed=12)
    Wt = _spread_targets(LOC, EXP) if which == "spread" else _tangency_targets(LOC)
    E, ptf = matlab_ewma(Wt / DTS, RET * DTS, [gamma])
    ref = matlab_turnover_calcs(E[:, 0, :], LOC, ptf[0])
    months, raw_w, real, den = _to_dicts(Wt, LOC, RET, DTS, legs_only=(which == "spread"))
    r = P.run_gamma(months, raw_w, real, den, gamma, smooth_base="dollar")
    assert r["gross_sharpe"] == pytest.approx(np.sqrt(12) * matlab_sharpe(ptf[0, 1:]))
    assert r["net_sharpe"] == pytest.approx(ref["net_sr"])
    assert r["turnover_kpp"] == pytest.approx(ref["turnover"])


def test_smoothing_turnover_is_eq13_not_half_raw():
    """A smoothed book whose gross weight is not 2: eq. 13 divides each month's trade by that month's gross weight;
    the alternative rule divides the mean trade by 2."""
    LOC, RET, DTS, EXP = _panel(seed=5)
    Wt = _spread_targets(LOC, EXP)
    months, raw_w, real, den = _to_dicts(Wt, LOC, RET, DTS, legs_only=True)
    r = P.run_gamma(months, raw_w, real, den, 0.8)
    books = kpp_smooth_books([raw_w[m] for m in months], [real[m].index for m in months], 0.8)
    a = [(b2.reindex(b1.index.union(b2.index)).fillna(0) - b1.reindex(b1.index.union(b2.index)).fillna(0)).abs().sum()
         for b1, b2 in zip(books[:-1], books[1:])]
    s = [b.abs().sum() for b in books[:-1]]
    assert r["turnover_kpp_scaled_weights"] == pytest.approx(np.mean(np.array(a) / np.array(s)))
    assert r["turnover_kpp_scaled_weights"] != pytest.approx(np.mean(a) / 2)
    old = P.run_gamma(months, raw_w, real, den, 0.8, turnover_rule="half_raw")
    assert old["turnover_kpp_scaled_weights"] == pytest.approx(np.mean(a) / 2)


# =============================================================== item 6: relative pricing error
def test_relative_pricing_error_as_alphanorm_by_hand():
    """min_t = 1 so a hand case is short: asset X has 2 months (kept), asset Y 3 months (kept), asset Z 1 month
    (dropped: N_i > min_t fails). X: r (2, 4), fit (1, 3): a = 1, rbar = 3. Y: r (1, 2, 3), fit (1, 2, 0): a = 1,
    rbar = 2. Weights 2/5 and 3/5. RPE = (0.4 x 1 + 0.6 x 1) / (0.4 x 9 + 0.6 x 4) = 1 / 6.
    Equation 9 (all assets, unweighted; Z: r 5, fit 0, a = 5, rbar = 5) = (1 + 1 + 25) / (9 + 4 + 25) = 27 / 38."""
    a = [2, 4, 1, 2, 3, 5]
    f = [1, 3, 1, 2, 0, 0]
    i = ["X", "X", "Y", "Y", "Y", "Z"]
    t = [0, 1, 0, 1, 2, 0]
    code = kpp_metrics.fit_metrics_their_code(a, f, i, t, min_t=1)
    assert code["rel_pricing_error"] == pytest.approx(100 / 6)
    assert kpp_metrics.fit_metrics(a, f, i, t)["rel_pricing_error"] == pytest.approx(100 * 27 / 38)
    assert kpp_metrics.RPE_HEADLINE == "code" and P.RPE_HEADLINE == "code"


def test_the_wrong_comment_is_gone():
    src = (ROOT / "reference_pipeline" / "kpp_metrics.py").read_text(encoding="utf-8")
    assert "Total R2 and the relative pricing error are the same in both" not in src


# =============================================================== item 8: no ridge
def test_tangency_has_no_ridge_by_default():
    """tanptfnext.m lines 8 to 20 with rf = 0, targetvol 0.01, written out."""
    rng = np.random.default_rng(2)
    F = rng.normal(0.01, 0.03, (5, 60))
    S, mu = np.cov(F), F.mean(axis=1)
    tw = np.linalg.solve(S, mu) / (np.ones(5) @ np.linalg.solve(S, mu))       # line 10
    if tw @ mu < 0:                                                           # line 11
        tw = -tw
    tw = tw * 0.01 / np.sqrt(tw @ S @ tw)                                     # lines 15 and 20
    assert np.allclose(tangency_weights(mu, S, ridge=P.TANGENCY_RIDGE), tw)
    assert P.TANGENCY_RIDGE == 0.0
    assert "RIDGE = float(TANGENCY_RIDGE)" in SRC and "    RIDGE = 1e-6\n" not in SRC


# =============================================================== item 7: ALS settings and warm start
def test_fit_settings_and_warm_start_are_passed(monkeypatch):
    calls = []

    class FakeBase:
        def __init__(self, n_factors=1, intercept=False, max_iter=10000, iter_tol=10e-6):
            self.kw = dict(n_factors=n_factors, intercept=intercept, max_iter=max_iter, iter_tol=iter_tol)

        def fit(self, X, y, Gamma=None, Factors=None):
            calls.append((self.kw, None if Gamma is None else np.array(Gamma),
                          None if Factors is None else np.array(Factors)))
            T = int(pd.Index(y.index.get_level_values(1)).nunique())
            self.Gamma = np.full((X.shape[1], self.kw["n_factors"]), 0.5)
            self.Factors = np.arange(self.kw["n_factors"] * T, dtype=float).reshape(self.kw["n_factors"], T)
            return self

    monkeypatch.setattr(P, "InstrumentedPCA", FakeBase)

    def data(T):
        idx = pd.MultiIndex.from_product([range(4), range(T)])
        return pd.DataFrame(np.ones((len(idx), 3)), index=idx), pd.Series(np.zeros(len(idx)), index=idx)

    X1, y1 = data(5)
    m1 = P.fit_ipca_kpp(X1, y1, prev=None, n_factors=2)
    X2, y2 = data(6)
    P.fit_ipca_kpp(X2, y2, prev=m1, n_factors=2)
    (kw1, g1, f1), (kw2, g2, f2) = calls
    assert kw1["max_iter"] == 2000 and kw1["iter_tol"] == 1e-4 and kw1["intercept"] is False   # Table_4.m 66 to 67
    assert g1 is None and f1 is None                                       # the first window: SVD (lines 163 to 166)
    assert np.allclose(g2, m1.Gamma)                                       # Gamma_Old = Gamma (line 168)
    assert f2.shape == (2, 6) and np.allclose(f2[:, :5], m1.Factors)       # F_Old = [Factor mean(Factor,2)] (line 169)
    assert np.allclose(f2[:, 5], m1.Factors.mean(axis=1))
    assert P.KPP_ALS_MAX_ITER_IS == 1000 and P.ALS_SETTINGS == "kpp"      # Table_3.m lines 100 to 101


def _matlab_als_step(G, W, X, Nts):
    """num_IPCA_estimate_ALS.m lines 34 to 100 without pre-specified factors."""
    L, K = G.shape
    T = X.shape[1]
    F = np.column_stack([np.linalg.solve(G.T @ W[:, :, t] @ G, G.T @ X[:, t]) for t in range(T)])   # line 55
    Numer, Denom = np.zeros(L * K), np.zeros((L * K, L * K))
    for t in range(T):                                                                               # lines 77 to 80
        Numer += np.kron(X[:, t], F[:, t]) * Nts[t]
        Denom += np.kron(W[:, :, t], np.outer(F[:, t], F[:, t])) * Nts[t]
    Gn = np.linalg.solve(Denom, Numer).reshape(L, K)                                                 # lines 82 to 84
    R1 = np.linalg.cholesky(Gn.T @ Gn).T                                                             # line 88
    R2 = np.linalg.svd(R1 @ F @ F.T @ R1.T)[0]                                                       # line 89
    Gn = Gn @ np.linalg.inv(R1) @ R2                                                                 # line 90
    F = np.linalg.solve(R2, R1 @ F)                                                                  # line 91
    sg = np.sign(F.mean(axis=1))                                                                     # lines 96 to 99
    sg[sg == 0] = 1
    return Gn * sg, F * sg[:, None]


def test_warm_start_really_runs_the_code_loop():
    """KPPInstrumentedPCA with real ipca: started from given Gamma and factors, it follows Table_4.m lines 173 to
    185 step for step (compared with the transcription of num_IPCA_estimate_ALS.m above)."""
    rng = np.random.default_rng(0)
    N, T, L, K = 60, 12, 4, 2
    idx = pd.MultiIndex.from_product([range(N), range(T)])
    Z = pd.DataFrame(rng.uniform(-0.5, 0.5, (N * T, L)), index=idx)
    Z[3] = 1.0
    y = pd.Series(Z.to_numpy() @ rng.normal(size=(L, K)) @ rng.normal(0.01, 0.05, (K, 1)).ravel()
                  + rng.normal(0, 0.05, N * T), index=idx)
    Zt = Z.to_numpy().reshape(N, T, L)
    yt = y.to_numpy().reshape(N, T)
    W = np.stack([Zt[:, t].T @ Zt[:, t] / N for t in range(T)], axis=2)
    X = np.column_stack([Zt[:, t].T @ yt[:, t] / N for t in range(T)])
    Nts = np.full(T, N)
    G0 = np.linalg.qr(rng.normal(size=(L, K)))[0]
    F0 = rng.normal(size=(K, T))
    m = P.KPPInstrumentedPCA(n_factors=K, intercept=False, max_iter=2000, iter_tol=1e-4)
    m.fit(X=Z, y=y, Gamma=G0, Factors=F0, quiet=True)
    assert m.warm_started_ is True
    G, F, tol, it = G0, F0, 1.0, 0
    while it <= 2000 and tol > 1e-4:                                       # Table_4.m line 176
        Gn, Fn = _matlab_als_step(G, W, X, Nts)
        tol = max(np.abs(Gn - G).max(), np.abs(Fn - F).max())
        G, F, it = Gn, Fn, it + 1
    assert m.n_iter_ == it
    assert np.allclose(m.Gamma, G, atol=1e-8) and np.allclose(m.Factors, F, atol=1e-8)
    cold = P.KPPInstrumentedPCA(n_factors=K, intercept=False, max_iter=2000, iter_tol=1e-4)
    cold.fit(X=Z, y=y, quiet=True)
    assert cold.warm_started_ is False


# =============================================================== item 4 and the defaults, end to end
def test_defaults_and_old_rules_switch():
    assert (P.SHARPE_DDOF_GROSS, P.TANGENCY_GROSS_MONTHS, P.NET_TIMING, P.SMOOTH_PORTFOLIOS, P.SMOOTH_BASE,
            P.SMOOTH_EXIT_RULE, P.SMOOTH_TURNOVER, P.RPE_HEADLINE, P.ALS_SETTINGS, P.TANGENCY_RIDGE) == \
        (0, "all", "kpp", "both", "scaled", "liquidate", "eq13", "code", "kpp", 0.0)
    assert P.matlab_align_suffix() == ""
    for flag in ("--sharpe-ddof1", "--tangency-gross-drop-first", "--net-timing", "--smooth-spread-only",
                 "--smooth-base", "--smooth-exit-rule", "--smooth-turnover-half-raw", "--rpe-headline",
                 "--als-package-defaults", "--tangency-ridge", "--pre-matlab-align"):
        assert f'"{flag}"' in SRC, flag


def _run_main(monkeypatch, root, **settings):
    import test_audit_2026_10_06_lookahead_canary as C
    df, _ = C.raw_panel(seed=7)
    r = C.ipca_returns(df, z_lag=1, seed=3)
    path = C.write_panel(df, r, root)
    # main() writes these two module values; monkeypatch records them so they are restored after the test
    monkeypatch.setattr(U, "SHARPE_DDOF", U.SHARPE_DDOF)
    monkeypatch.setattr(kpp_metrics, "RPE_HEADLINE", kpp_metrics.RPE_HEADLINE)
    for k, v in dict(DATA_PATH=path, PROJECT_ROOT=root, CHARS=list(C.CHARS), CHAR_LAGS={c: 1 for c in C.CHARS},
                     CHAR_FILES={}, BASE_PANEL_CHARS=list(C.CHARS) + ["spread_dur", "oas"], K=2, N_INIT=36,
                     RUN_BOOTSTRAP=False, **settings).items():
        monkeypatch.setattr(P, k, v)
    P.main(fast=True, window="full", universe="all", dump_oos=True)
    js = [j for j in sorted((root / "results").glob("reference_run_fast*.json"))]
    assert len(js) == 1, js
    return js[0], json.loads(js[0].read_text())


def test_main_end_to_end_defaults(monkeypatch, tmp_path):
    jp, js = _run_main(monkeypatch, tmp_path)
    ma = js["matlab_align_2026_10_24"]
    assert ma["gross_sharpe_sd_divisor"] == "N" and ma["net_timing"] == "kpp" and ma["tangency_ridge"] == 0.0
    assert ma["als"]["settings"] == "kpp" and ma["als"]["cold_starts"] == 1 and ma["als"]["warm_starts"] >= 1
    ms = pd.read_csv(jp.with_name(jp.stem + "_monthly.csv"))
    # item 4: the tangency gross ratio covers every out-of-sample month, divisor N
    tg = ms["tangency_gross"].to_numpy(dtype=float)
    assert np.isfinite(tg).all() and ma["gross_months_tangency"] == len(tg)
    assert js["tangency_gross_sharpe"] == pytest.approx(np.sqrt(12) * matlab_sharpe(tg), rel=1e-6)
    assert js["gross_sharpe"] == pytest.approx(np.sqrt(12) * matlab_sharpe(ms["ls_gross"].to_numpy(dtype=float)), rel=1e-6)
    # item 5: the spread net months are t0 .. T-1, the last month's row empty; rebuilt from the saved predictions
    assert np.isnan(ms["ls_net_19bp_scaled_weights"].iloc[-1]) and np.isfinite(ms["ls_net_19bp_scaled_weights"].iloc[:-1]).all()
    pr = pd.read_parquet(jp.with_name(jp.stem + "_oos_predictions.parquet"))
    months = sorted(pr["month"].unique())
    books = [P.ls_weights(pr[pr["month"] == m]) for m in months]
    gross = [P.ls_return(pr[pr["month"] == m]) for m in months]
    assert js["net_sharpe_scaled_weights"] == pytest.approx(kpp_forward_costs(books, gross)["net_sharpe"], rel=1e-9)
    assert np.isnan(ms["tangency_net_19bp_scaled_weights"].iloc[-1])
    assert ma["net_months_tangency"] == len(tg) - 1
    # item 1: both portfolios smoothed over the same grid; gamma 0 is the unsmoothed book
    assert set(js["tangency_gamma_sweep"]) == set(js["gamma_sweep"]) and len(js["gamma_sweep"]) == 10
    t0 = js["tangency_gamma_sweep"]["0.0"]
    assert t0["gross_sharpe"] == pytest.approx(js["tangency_gross_sharpe"], abs=1e-8)
    assert t0["net_sharpe_scaled_weights"] == pytest.approx(js["tangency_net_sharpe_scaled_weights"], abs=1e-8)
    assert js["gamma_sweep"]["0.3"]["exit_rule"] == "liquidate" and js["smoothing_exit_rule"] == "liquidate"
    # item 6: the headline relative pricing error is alphanorm.m's
    assert js["rpe_headline"] == "alphanorm_code"
    assert js["rel_pricing_error_headline"] == js["fit_stats_oos"]["their_code"]["individual_bonds"]["rel_pricing_error"]


def test_main_end_to_end_old_rules(monkeypatch, tmp_path):
    jp, js = _run_main(monkeypatch, tmp_path, **P.OLD_RULES_BEFORE_2026_10_24)
    assert jp.stem.endswith("_premat")
    ms = pd.read_csv(jp.with_name(jp.stem + "_monthly.csv"))
    tg = ms["tangency_gross"].to_numpy(dtype=float)[1:]
    assert js["tangency_gross_sharpe"] == pytest.approx(np.sqrt(12) * tg.mean() / tg.std(ddof=1), rel=1e-6)
    assert js["tangency_gamma_sweep"] == {} and js["smoothing_exit_rule"] == "carry"
    assert js["matlab_align_2026_10_24"]["als"]["warm_starts"] == 0
    assert np.isfinite(ms["ls_net_19bp_scaled_weights"]).all()                 # every month charged (the build too)


# =============================================================== Kelly and Pruitt's panel, saved outputs, no refit
KP_MONTHLY = ROOT / "results" / "kp2022_public_run_full_check18oct_monthly.csv"
KP_OOS = ROOT / "results" / "kp2022_public_run_full_check18oct_oos.parquet"
KP_JSON = ROOT / "results" / "kp2022_public_run_full_check18oct.json"


@pytest.mark.skipif(not (KP_MONTHLY.exists() and KP_OOS.exists() and KP_JSON.exists()), reason="KP check-run outputs absent")
def test_kp_panel_reproduces_table_ix_and_x():
    """KP2022 Table IX/X (p.14): gross 4.17 (spread) and 6.99 (tangency); net 1.54 and 2.94 on the dollar base.
    Saved outputs of our run on their panel, no refit. Full log: tools/kp_panel_check_matlab_align_2026_10_24.py."""
    m = pd.read_csv(KP_MONTHLY)
    assert round(annualised_sharpe(m["spread_gross"].to_numpy(float)), 2) == 4.17
    assert round(annualised_sharpe(m["tangency_gross"].to_numpy(float)), 2) == 6.99
    oos = pd.read_parquet(KP_OOS)
    oos["month"] = pd.to_datetime(oos["date"]).dt.to_period("M")
    months = sorted(oos["month"].unique())
    g = [oos[oos["month"] == mm] for mm in months]
    books_d = [P.dollar_positions(P.ls_weights(x), x.set_index("cusip")["scale_den"]) for x in g]
    gross = [P.ls_return(x) for x in g]
    assert round(kpp_forward_costs(books_d, gross)["net_sharpe"], 2) == 1.54
    # tangency: the bond books were not saved; the same trades as the json's figure, paired as the code pairs them
    j = json.loads(KP_JSON.read_text())
    t = m["tangency_gross"].to_numpy(float)
    mean_cost = t[1:].mean() - j["tangency_net_sharpe"] * t[1:].std(ddof=1) / np.sqrt(12)
    assert round(annualised_net_sharpe(t[:-1] - mean_cost, t[:-1]), 2) == 2.94
