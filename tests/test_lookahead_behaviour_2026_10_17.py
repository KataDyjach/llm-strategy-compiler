"""Look-ahead behaviour tests on the REAL pipeline.main.

The synthetic OSBAP-shaped panel of tests/test_audit_2026_10_06_lookahead_canary.py is used with a coded return: the
DtS-scaled return of bond i in month m is (i + 1) / 1000 + m / 1,000,000, so every return the model sees can be decoded
back to its bond and its month. Characteristic c1 of bond i in month m is a different permutation of the bonds every
month, so its within-month ranking says which month it came from. The IPCA model and the out-of-sample prediction are
wrapped (not edited) to record what they receive.

  1. Dependent-variable alignment (A3): on every training row the return is the row's own month m, and c1 is the month
     m-1 value: the signal is dated before the return it explains.
  2. Guard 6: every month the model is fitted on returns of months strictly before the month it predicts.
  3. Guard 7: the tradable expected return is B x (the mean of the TRAINING factors), never B x (the test month's factor).
  4. The factor history that sets the tangency weights ends before the month whose factor is then earned.
  5. Cross-sectional canary: changing every characteristic of the last month leaves the first fit's
     characteristics (ranked and scaled) unchanged."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
pytest.importorskip("ipca")
pytestmark = pytest.mark.slow
import test_audit_2026_10_06_lookahead_canary as C   # noqa: E402  (the harness: raw_panel, write_panel, run_main)
P = C.P

N_B, N_M = 60, 50


def _panel(seed=5, change_last=False):
    df, dates = C.raw_panel(seed, n_bonds=N_B, n_months=N_M)
    i = df["cusip"].str[3:8].astype(int).to_numpy()
    m = np.searchsorted(np.sort(df["date"].unique()), df["date"].to_numpy())
    df["c1"] = ((i * 7 + m * 13) % N_B).astype(float)            # a different permutation every month
    if change_last:
        last = m == N_M - 1
        rng = np.random.default_rng(99)
        for c in C.CHARS:
            df.loc[last, c] = rng.standard_normal(int(last.sum()))
    r = (i + 1) / 1000.0 + m / 1_000_000.0
    return df, r, i, m


def _decode(y):
    y = np.asarray(y, dtype=float) * 1000.0
    i = np.floor(y + 1e-6).astype(int) - 1
    m = np.rint((y - (i + 1)) * 1000.0).astype(int)
    return i, m


def _run(monkeypatch, tmp_path, change_last=False):
    df, r, i, m = _panel(change_last=change_last)
    fits, preds = [], []
    Base = P.InstrumentedPCA

    class Rec(Base):
        def fit(self, X, y, **kw):
            self._rec_X, self._rec_y = X.copy(), np.asarray(y, dtype=float).copy()
            fits.append(self)
            return super().fit(X=X, y=y, **kw)

    orig = P._oos_predict

    def wrapped(regr, X_te, y_te, *a, **k):
        out = orig(regr, X_te, y_te, *a, **k)
        preds.append((regr, np.asarray(X_te, dtype=float).copy(), np.asarray(y_te, dtype=float).copy(), out))
        return out

    monkeypatch.setattr(P, "InstrumentedPCA", Rec)
    monkeypatch.setattr(P, "_oos_predict", wrapped)
    C.run_main(monkeypatch, tmp_path, C.write_panel(df, r, tmp_path))
    return df, fits, preds


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        res = _run(mp, tmp_path_factory.mktemp("beh"))
    finally:
        mp.undo()          # undone at once, so the recorders cannot leak into the other tests (pytest-randomly reorders them)
    return res


def _alignment(df, fits):
    """Over EVERY fit: (lowest within-month rank correlation of c1 with its month m-1 value, highest with its month m
    value). Also requires the model's month index to advance one calendar month at a time with the return month."""
    lo, hi = 1.0, -1.0
    for f in fits:
        a, b = _alignment_one(df, f)
        lo, hi = min(lo, a), max(hi, b)
    return lo, hi


def _alignment_one(df, fit):
    X, y = fit._rec_X, fit._rec_y
    bi, bm = _decode(y)
    assert (np.abs(y * 1000 - (bi + 1) - bm / 1000) < 1e-6).all(), "returns are not the coded ones: the decode is invalid"
    c1 = df.pivot(index="cusip", columns="date", values="c1").to_numpy()      # bonds x months, bond order = i
    x1 = X["c1"].to_numpy()
    t_idx = X.index.get_level_values(1).to_numpy()
    lag_ok, same_ok = [], []
    for t in np.unique(t_idx):
        sel = t_idx == t
        assert len(np.unique(bm[sel])) == 1, "one model month mixes returns of two calendar months"
        mm = int(np.unique(bm[sel])[0])
        lag_ok.append(pd.Series(x1[sel]).corr(pd.Series(c1[bi[sel], mm - 1]), method="spearman"))
        same_ok.append(pd.Series(x1[sel]).corr(pd.Series(c1[bi[sel], mm]), method="spearman"))
    months = np.array([int(np.unique(bm[t_idx == t])[0]) for t in np.unique(t_idx)])
    assert (np.diff(months) == np.diff(np.unique(t_idx))).all(), "the model's month index and the return month drift apart"
    return min(lag_ok), max(same_ok)


def test_dependent_variable_is_the_rows_own_month_and_the_signal_the_month_before(run):
    df, fits, _ = run
    lo, hi = _alignment(df, fits)
    assert lo > 0.999, f"c1 on a row is not the month m-1 value (lowest rank correlation {lo:.3f})"
    assert hi < 0.9, "c1 also matches the return month: the test cannot tell the two apart"


def test_the_run_stops_when_the_lag_is_removed(monkeypatch, tmp_path):
    """The bug the first test targets, put in for this test only: no calendar lag. The pipeline's own Stage 1b
    self-check (pipeline.py, 'lag self-check failed') must stop the run before any model is fitted."""
    monkeypatch.setattr(P, "lag_by_calendar", lambda df, plan: df.reset_index(drop=True))
    with pytest.raises(AssertionError, match="lag self-check failed"):
        _run(monkeypatch, tmp_path)


def test_every_fit_uses_only_months_before_the_month_it_predicts(run):
    _, _, preds = run
    assert len(preds) >= 10
    for regr, _X, y_te, _ in preds:
        _, tm = _decode(y_te)
        _, fm = _decode(regr._rec_y)
        assert len(np.unique(tm)) == 1
        assert fm.max() < tm[0], f"the model predicting month {tm[0]} was fitted on month {fm.max()}"


def test_expected_return_uses_the_training_factor_mean(run):
    _, _, preds = run
    for regr, X_te, _y_te, (y_fit, y_exp, f_t, _F_train, _W_f) in preds:
        G = np.asarray(regr.Gamma)
        Xa = np.column_stack([X_te, np.ones(len(X_te))]) if G.shape[0] == X_te.shape[1] + 1 else X_te
        B = Xa @ G
        F = np.asarray(regr.Factors); F = F if F.shape[0] == G.shape[1] else F.T
        assert np.allclose(y_exp, B @ F.mean(axis=1)), "the expected return is not B x the training factor mean"
        assert not np.allclose(y_exp, B @ f_t), "the expected return equals B x the test month's factor"
        assert np.allclose(y_fit, B @ f_t)


def test_tangency_history_ends_before_the_month_it_trades(run):
    _, _, preds = run
    for regr, _X, y_te, (_yf, _ye, _ft, F_train, _W) in preds:
        _, tm = _decode(y_te)
        fit_months = np.unique(_decode(regr._rec_y)[1])
        assert F_train.shape[1] == len(fit_months), "the factor history is not the fitted training months"
        F = np.asarray(regr.Factors); F = F if F.shape[0] == F_train.shape[0] else F.T
        assert np.array_equal(F_train, F), "the factor history is not the fitted model's own training factors"
        assert fit_months.max() < tm[0], "the tangency history contains the month whose factor it then earns"


def test_the_rating_filter_reads_the_previous_months_rating(monkeypatch, tmp_path):
    """--max-rating (and the universe filters) must act on the formation month. A synthetic rating of 1 in
    even months and 20 in odd months, with --max-rating 16: if the filter reads the lagged rating, every return month kept
    follows an even month, so it is odd; if it read the return month's own rating, the kept months would be even."""
    df, r, i, m = _panel()
    df["rating"] = np.where(m % 2 == 0, 1.0, 20.0)
    fits = []
    Base = P.InstrumentedPCA

    class Rec(Base):
        def fit(self, X, y, **kw):
            self._rec_y = np.asarray(y, dtype=float).copy(); fits.append(self)
            return super().fit(X=X, y=y, **kw)
    monkeypatch.setattr(P, "InstrumentedPCA", Rec)
    path = C.write_panel(df, r, tmp_path)
    monkeypatch.setattr(P, "DATA_PATH", path); monkeypatch.setattr(P, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(P, "CHARS", list(C.CHARS)); monkeypatch.setattr(P, "CHAR_LAGS", {c: 1 for c in C.CHARS})
    monkeypatch.setattr(P, "CHAR_FILES", {}); monkeypatch.setattr(P, "BASE_PANEL_CHARS", list(C.CHARS) + ["spread_dur", "oas", "rating"])
    monkeypatch.setattr(P, "K", 2); monkeypatch.setattr(P, "N_INIT", 12); monkeypatch.setattr(P, "RUN_BOOTSTRAP", False)
    P.main(fast=True, window="full", universe="all", max_rating=16)
    kept = np.unique(_decode(fits[0]._rec_y)[1])
    assert len(kept) > 5 and (kept % 2 == 1).all(), f"months kept by --max-rating: {kept}; the filter read the return month's rating"


def test_the_index_like_filter_reads_the_previous_months_face_value(monkeypatch, tmp_path):
    """The face-value cut reads the formation month: a synthetic face value of $300 million in even months and $100 million in odd months,
    universe index_like: on the lagged face value every kept return month follows an even month, so it is odd."""
    df, r, i, m = _panel()
    df["fce_val"] = np.where(m % 2 == 0, 300_000.0, 100_000.0)
    fits = []
    Base = P.InstrumentedPCA

    class Rec(Base):
        def fit(self, X, y, **kw):
            self._rec_y = np.asarray(y, dtype=float).copy(); fits.append(self)
            return super().fit(X=X, y=y, **kw)
    monkeypatch.setattr(P, "InstrumentedPCA", Rec)
    path = C.write_panel(df, r, tmp_path)
    monkeypatch.setattr(P, "DATA_PATH", path); monkeypatch.setattr(P, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(P, "CHARS", list(C.CHARS)); monkeypatch.setattr(P, "CHAR_LAGS", {c: 1 for c in C.CHARS})
    monkeypatch.setattr(P, "CHAR_FILES", {}); monkeypatch.setattr(P, "BASE_PANEL_CHARS", list(C.CHARS) + ["spread_dur", "oas", "fce_val"])
    monkeypatch.setattr(P, "K", 2); monkeypatch.setattr(P, "N_INIT", 12); monkeypatch.setattr(P, "RUN_BOOTSTRAP", False)
    P.main(fast=True, window="full", universe="index_like")
    kept = np.unique(_decode(fits[0]._rec_y)[1])
    assert len(kept) > 5 and (kept % 2 == 1).all(), f"months kept by index_like: {kept}; the filter read the return month's face value"


def test_changing_the_last_month_leaves_earlier_ranked_characteristics_unchanged(run, monkeypatch, tmp_path):
    _, fits, _ = run
    _, fits2, _ = _run(monkeypatch, tmp_path, change_last=True)
    a, b = fits[0]._rec_X, fits2[0]._rec_X
    assert a.shape == b.shape and np.array_equal(a.to_numpy(), b.to_numpy()), \
        "a change in the last month changed the ranked characteristics of the first training window"
