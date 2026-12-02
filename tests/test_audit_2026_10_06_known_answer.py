"""
Audit test (b): a known-answer end-to-end test of the
expanding-window IPCA loop in pipeline.main, plus unit checks of _oos_predict.

Simulated IPCA panel: K = 2 latent factors, 5 characteristics plus the
constant, 80 months, 200 bonds, every bond present every month. The return
earned in month t is z_{t-1}' Gamma f_t + e, z_{t-1} the rank-standardised
characteristics dated t-1 and a constant, f_t iid N(lambda, I) with a large
premium lambda = (1.0, 0.6) per month. main() runs with MONTHLY refits
(fast=False), so every one of the 43 out-of-sample months gets its own fit.

  * true panel: the out-of-sample spread Sharpe must be high and POSITIVE;
  * the same returns shuffled across bonds within each month (the cross-
    sectional link to the characteristics destroyed, the monthly mean kept):
    the spread Sharpe must be near zero;
  * shuffled and cross-sectionally demeaned (no level premium either): the
    tangency Sharpe must be near zero too.

Bugs monkeypatched in (source untouched), each of which the guards must catch:
  * sorting on the FITTED value B f_t (the test month's realised factor)
    instead of the expected value B f_bar: the shuffled spread Sharpe is then
    large, so the shuffle guard fires;
  * the sort direction reversed: the true-panel Sharpe is then negative, so
    the sign guard fires;
  * f_bar taken as the last training month's factor rather than the training
    mean (KPP p.1976 fn 12, RFITS_pred = CHARS * Gamma * Lambda with Lambda =
    mean of the training factors, Table_4.m lines 187 to 191): the formula
    check on _oos_predict fires.
A recorder also checks, for every out-of-sample month, that the last fit
before the prediction used only months strictly before the test month.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
pytest.importorskip("ipca")
pytestmark = pytest.mark.slow   # runs pipeline.main on a synthetic panel, about 30 to 60 s per file

from test_audit_2026_10_06_lookahead_canary import (  # noqa: E402
    CHARS, HIGH, ZERO, N_MONTHS, P, ipca_returns, raw_panel, run_main, write_panel)

SEED = 23


def _panel(shuffle: bool = False, demean: bool = False, seed: int = SEED):
    df, _ = raw_panel(seed)
    r = ipca_returns(df, z_lag=1, seed=seed)
    if shuffle:
        rng = np.random.default_rng(seed + 7)
        r = r.copy()
        for _, ix in df.groupby("date").indices.items():
            r[ix] = r[rng.permutation(ix)]
            if demean:
                r[ix] = r[ix] - r[ix].mean()
    return df, r


def _run(monkeypatch, tmp_path, **kw):
    df, r = _panel(**kw)
    res = run_main(monkeypatch, tmp_path, write_panel(df, r, tmp_path), k=2, fast=False)
    print(f"AUDIT {kw}: spread {res['gross_sharpe']:.3f}  tangency "
          f"{res['tangency_gross_sharpe']:.3f}  OOS R2 {res['oos_r2']:.3f}", file=sys.stderr)
    return res


def _sorted_on_fitted(monkeypatch):
    orig = P._oos_predict

    def leaky(regr, X, y):
        y_fit, y_exp, f_t, F, W = orig(regr, X, y)
        return y_fit, y_fit, f_t, F, W          # BUG: sort on B f_t
    monkeypatch.setattr(P, "_oos_predict", leaky)


def _sorted_backwards(monkeypatch):
    orig = P._oos_predict

    def backwards(regr, X, y):
        y_fit, y_exp, f_t, F, W = orig(regr, X, y)
        return y_fit, -y_exp, f_t, F, W         # BUG: long the lowest expected return
    monkeypatch.setattr(P, "_oos_predict", backwards)


# --------------------------------------------------------------- correct code
def test_true_panel_spread_and_tangency_high_and_positive(monkeypatch, tmp_path):
    res = _run(monkeypatch, tmp_path)
    assert res["oos_months"] == N_MONTHS - 1 - 36
    assert res["gross_sharpe"] > HIGH
    assert res["tangency_gross_sharpe"] > HIGH
    m = res["monthly"]
    q = m[[f"q{k}_mean_scaled_return" for k in range(1, 6)]].mean().to_numpy()
    assert q[4] > q[0], "top quintile of expected return must earn more than the bottom"
    # leg arithmetic: long minus short is the spread return, month by month
    assert np.allclose(m["long_leg"] - m["short_leg"], m["ls_gross"], atol=1e-7)


def test_shuffled_returns_give_no_spread_sharpe(monkeypatch, tmp_path):
    res = _run(monkeypatch, tmp_path, shuffle=True)
    assert abs(res["gross_sharpe"]) < ZERO


def test_shuffled_demeaned_returns_give_no_tangency_sharpe(monkeypatch, tmp_path):
    res = _run(monkeypatch, tmp_path, shuffle=True, demean=True)
    assert abs(res["tangency_gross_sharpe"]) < ZERO
    assert abs(res["gross_sharpe"]) < ZERO


# --------------------------------------------------------------- bugs in
def test_shuffle_guard_fires_when_sorting_on_the_realised_factor(monkeypatch, tmp_path):
    _sorted_on_fitted(monkeypatch)
    res = _run(monkeypatch, tmp_path, shuffle=True)
    assert not abs(res["gross_sharpe"]) < ZERO, res["gross_sharpe"]


def test_sign_guard_fires_when_the_sort_is_reversed(monkeypatch, tmp_path):
    _sorted_backwards(monkeypatch)
    res = _run(monkeypatch, tmp_path)
    assert not res["gross_sharpe"] > HIGH, res["gross_sharpe"]
    assert res["gross_sharpe"] < -HIGH


# --------------------------------------------------------------- the loop never sees the test month
def test_every_fit_ends_before_its_test_month(monkeypatch, tmp_path):
    fits, preds = [], []
    Base = P.InstrumentedPCA

    class Recorder(Base):
        def fit(self, X, y, *a, **k):
            fits.append(int(np.max(X.index.get_level_values(1))))
            return super().fit(X, y, *a, **k)
    orig = P._oos_predict

    def rec(regr, X, y):
        preds.append(fits[-1])
        return orig(regr, X, y)
    monkeypatch.setattr(P, "InstrumentedPCA", Recorder)
    monkeypatch.setattr(P, "_oos_predict", rec)
    _run(monkeypatch, tmp_path)
    n_oos = N_MONTHS - 1 - 36
    assert len(preds) == n_oos
    for k, last_train_t in enumerate(preds):
        test_t = 36 + k                      # t_idx of the k-th test month
        assert last_train_t == test_t - 1, (k, last_train_t, test_t)


# --------------------------------------------------------------- _oos_predict formulas
def _fitted_model(seed=5):
    from ipca import InstrumentedPCA
    df, r = _panel(seed=seed)
    df = df.assign(r=r)
    df = df[df["date"] > df["date"].min()].copy()          # month 1 has no lagged z
    for c in CHARS:                                          # z = rank of the t-1 value
        s = df[["cusip", "date", c]].copy()
        df[c] = s.groupby("date")[c].rank() / (s.groupby("date")[c].transform("count") + 1) - 0.5
    t_idx = pd.factorize(df["date"], sort=True)[0]
    e_idx = pd.factorize(df["cusip"])[0]
    tr = t_idx < 40
    idx = pd.MultiIndex.from_arrays([e_idx[tr], t_idx[tr]])
    X = pd.DataFrame(df.loc[tr, CHARS].to_numpy(), index=idx, columns=CHARS)
    X["const"] = 1.0
    m = InstrumentedPCA(n_factors=2, intercept=False)
    m.fit(X=X, y=pd.Series(df.loc[tr, "r"].to_numpy(), index=idx))
    te = t_idx == 40
    return m, df.loc[te, CHARS].to_numpy(), df.loc[te, "r"].to_numpy()


def _formula_ok(predict) -> bool:
    m, X, y = _fitted_model()
    y_fit, y_exp, f_t, F, W = predict(m, X, y)
    Z = np.column_stack([X, np.ones(len(X))])
    G = np.asarray(m.Gamma)
    lam = np.asarray(m.Factors).mean(axis=1)        # KPP: Lambda = mean of the training factors
    B = Z @ G
    f_ols = np.linalg.solve(B.T @ B, B.T @ y)
    return (np.allclose(y_exp, Z @ G @ lam, atol=1e-10)
            and np.allclose(f_t, f_ols, atol=1e-10)
            and np.allclose(y_fit, B @ f_ols, atol=1e-10)
            and np.allclose(W @ y, f_ols, atol=1e-10)       # factor = bond portfolio W r
            and np.asarray(F).shape[1] == 40)               # training months only


def test_oos_predict_is_kpp_footnote_12():
    assert _formula_ok(P._oos_predict)


def test_formula_check_fires_on_last_month_factor():
    orig = P._oos_predict

    def last_month(regr, X, y):
        y_fit, y_exp, f_t, F, W = orig(regr, X, y)
        Z = np.column_stack([X, np.ones(len(X))])
        return y_fit, Z @ np.asarray(regr.Gamma) @ np.asarray(F)[:, -1], f_t, F, W
    assert not _formula_ok(last_month)
