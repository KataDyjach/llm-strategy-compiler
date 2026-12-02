"""
Audit test (a): a look-ahead canary on pipeline.main itself.

A small synthetic OSBAP-shaped panel is written to a temporary directory and
pipeline.main is run on it unchanged (only the module's paths, characteristic
list and K are pointed at the synthetic data). The raw characteristics are
drawn independently every month, so a characteristic carries no information
about any month other than its own.

  * KNOWABLE case: the credit excess return EARNED IN month t (row t, as in
    the OSBAP panel) is a function of the characteristic dated month-end t-1,
    the characteristic available when the position is opened. The pipeline
    must find it: high, positive out-of-sample spread Sharpe.
  * UNKNOWABLE case: the return earned in month t is a function of the
    characteristic dated month-end t (the "next month's" characteristic, seen
    only after the return). The pipeline must NOT find it: spread Sharpe near 0.

Each guard is shown to fail on the bug it targets by monkeypatching the bug in
for the duration of one test (the source is never edited):
  * no lag (lag_by_calendar replaced by the identity): the unknowable case
    then shows a very high Sharpe, so the canary fires;
  * a two-month lag (lag_by_calendar asked for k + 1 months): the knowable case
    then shows no Sharpe, so the canary fires in the "too low" direction.

The harness (write_panel, run_main) is imported by
tests/test_audit_2026_10_06_known_answer.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference_pipeline"))

pytest.importorskip("ipca")
pytestmark = pytest.mark.slow   # runs pipeline.main on a synthetic panel, about 30 to 60 s per file
from reference_pipeline import pipeline as P  # noqa: E402

CHARS = ["c1", "c2", "c3", "c4", "c5"]
N_BONDS, N_MONTHS = 200, 80
HIGH, ZERO = 2.0, 1.2      # thresholds on the annualised spread Sharpe


def raw_panel(seed: int, n_bonds: int = N_BONDS, n_months: int = N_MONTHS):
    """Keys plus iid raw characteristics, one row per bond-month, every bond
    present every month. Returns (frame, dates)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2004-01-31", periods=n_months, freq="ME")
    cus = [f"SYN{i:05d}X" for i in range(n_bonds)]
    df = pd.DataFrame({"cusip": np.repeat(cus, n_months),
                       "date": np.tile(dates, n_bonds)})
    for c in CHARS:
        df[c] = rng.standard_normal(len(df))
    return df.sort_values(["date", "cusip"]).reset_index(drop=True), dates


def rank_by_month(df: pd.DataFrame, col: str) -> pd.Series:
    r = df.groupby("date")[col].rank(method="average")
    n = df.groupby("date")[col].transform("count")
    return r / (n + 1) - 0.5


def shift_months(df: pd.DataFrame, col: str, k: int) -> pd.Series:
    """Value of `col` for the same bond k calendar months EARLIER (k > 0)."""
    s = df[["cusip", "date", col]].copy()
    s["date"] = s["date"] + pd.offsets.MonthEnd(k)
    return df[["cusip", "date"]].merge(s, on=["cusip", "date"], how="left")[col]


def write_panel(df: pd.DataFrame, r_dts: np.ndarray, root: Path) -> Path:
    """Complete the OSBAP columns so that r_dts is exactly the DtS-scaled
    credit excess return main() will build: spread_dur 5, oas 1% gives DtS
    4.25 x 5 x 0.01 = 0.2125, floored to 0.25, so r_exc = 0.25 x r_dts."""
    out = df.copy()
    out["tret"] = 0.001
    out["ret_vw"] = 0.25 * np.asarray(r_dts, dtype=float) + out["tret"]
    out["country"] = "USA"
    out["ret_type"] = "standard"
    out["spread_dur"] = 5.0
    out["oas"] = 0.01
    out["md_dur"] = 5.0
    out["cs"] = 0.01
    (root / "results").mkdir(parents=True, exist_ok=True)
    path = root / "panel.parquet"
    out.to_parquet(path, index=False)
    return path


def run_main(monkeypatch, root: Path, panel_path: Path, k: int = 2,
             fast: bool = True) -> dict:
    """Run pipeline.main on the synthetic panel; return the results json plus
    the monthly series."""
    monkeypatch.setattr(P, "DATA_PATH", panel_path)
    monkeypatch.setattr(P, "PROJECT_ROOT", root)
    monkeypatch.setattr(P, "CHARS", list(CHARS))
    monkeypatch.setattr(P, "CHAR_LAGS", {c: 1 for c in CHARS})
    monkeypatch.setattr(P, "CHAR_FILES", {})
    monkeypatch.setattr(P, "BASE_PANEL_CHARS", list(CHARS) + ["spread_dur", "oas"])
    monkeypatch.setattr(P, "K", k)
    monkeypatch.setattr(P, "N_INIT", 36)
    monkeypatch.setattr(P, "RUN_BOOTSTRAP", False)
    P.main(fast=fast, window="full", universe="all")      # the synthetic panel has no FISD files
    name = "reference_run_fast" if fast else "reference_run_full"
    js = sorted((root / "results").glob(f"{name}*.json"))      # suffixed outside the primary universe
    js = [j for j in js if not j.stem.endswith(("_factors", "_gamma"))]
    assert len(js) == 1, js
    res = json.loads(js[0].read_text())
    res["monthly"] = pd.read_csv(js[0].with_name(js[0].stem + "_monthly.csv"), index_col=0)
    return res


def ipca_returns(df: pd.DataFrame, z_lag: int, seed: int,
                 lam=(1.0, 0.6), sig_f=(1.0, 1.0), sig_e=0.5,
                 gamma: np.ndarray | None = None) -> np.ndarray:
    """r_dts on row t = z' Gamma f_t + e, with z the rank-standardised raw
    characteristics of calendar month t - z_lag plus a constant, f_t iid
    N(lam, diag(sig_f^2)). z_lag = 1: the characteristic dated t-1 (knowable);
    z_lag = 0: the one dated t (seen only after the return)."""
    rng = np.random.default_rng(seed + 1)
    if gamma is None:
        gamma = np.array([[1.0, 0.0],      # c1
                          [0.6, 0.0],      # c2
                          [0.0, 1.0],      # c3
                          [0.0, -0.6],     # c4
                          [0.0, 0.0],      # c5 (irrelevant)
                          [0.1, 0.1]])     # constant
    Z = []
    for c in CHARS:
        v = shift_months(df, c, z_lag) if z_lag else df[c]
        tmp = df[["date"]].assign(v=v.to_numpy())
        Z.append(rank_by_month(tmp, "v").to_numpy())
    Z.append(np.ones(len(df)))
    Z = np.column_stack(Z)
    dates = np.sort(df["date"].unique())
    F = rng.normal(np.asarray(lam), np.asarray(sig_f), size=(len(dates), gamma.shape[1]))
    f_row = F[np.searchsorted(dates, df["date"].to_numpy())]
    r = np.einsum("nk,nk->n", Z @ gamma, f_row) + sig_e * rng.standard_normal(len(df))
    return np.where(np.isfinite(r), r, 0.0)   # month 1 has no t-1 value; main drops it anyway


# --------------------------------------------------------------------------
# the two canary cases on correct code
# --------------------------------------------------------------------------
def _case(monkeypatch, tmp_path, z_lag, seed=11):
    df, _ = raw_panel(seed)
    r = ipca_returns(df, z_lag=z_lag, seed=seed)
    res = run_main(monkeypatch, tmp_path, write_panel(df, r, tmp_path))
    print(f"AUDIT z_lag={z_lag}: spread gross Sharpe {res['gross_sharpe']:.3f}, "
          f"tangency {res['tangency_gross_sharpe']:.3f}, OOS R2 {res['oos_r2']:.3f}", file=sys.stderr)
    return res


def test_knowable_signal_is_found(monkeypatch, tmp_path):
    res = _case(monkeypatch, tmp_path, z_lag=1)
    assert res["gross_sharpe"] > HIGH, res["gross_sharpe"]
    assert res["oos_months"] == N_MONTHS - 1 - 36


def test_unknowable_signal_is_not_found(monkeypatch, tmp_path):
    res = _case(monkeypatch, tmp_path, z_lag=0)
    assert abs(res["gross_sharpe"]) < ZERO, res["gross_sharpe"]


# --------------------------------------------------------------------------
# the same guards with the bug monkeypatched in: they must fire
# --------------------------------------------------------------------------
def test_canary_fires_when_the_lag_is_removed(monkeypatch, tmp_path):
    """Bug: no calendar lag. The unknowable signal is then 'found'."""
    monkeypatch.setattr(P, "lag_by_calendar", lambda df, plan: df.reset_index(drop=True))
    # the Stage 1b self-check stops the run before the Sharpe ratio can show the leak
    with pytest.raises(AssertionError, match="lag self-check failed"):
        _case(monkeypatch, tmp_path, z_lag=0)


def test_canary_fires_when_the_lag_is_two_months(monkeypatch, tmp_path):
    """Bug: a look-back slip of one month (lag 2). The knowable signal is lost."""
    orig = P.lag_by_calendar
    monkeypatch.setattr(P, "lag_by_calendar",
                        lambda df, plan: orig(df, {c: (k + 1 if k > 0 else 0) for c, k in plan.items()}))
    with pytest.raises(AssertionError, match="lag self-check failed"):     # the Stage 1b self-check
        _case(monkeypatch, tmp_path, z_lag=1)
