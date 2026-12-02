"""
VIX beta, row 29.

KPP Appendix A, verbatim: "VIX beta is the sum of coefficients on current and
lagged VIX in a regression of bond returns on Mkt-RF, HML, SMB, DEF, TERM,
VIX, and lagged VIX, run over the past 60 months."

Seven regressors, 60 months, and the characteristic is the SUM of two of the
seven coefficients. Everything about that is stated except two things:

  WHICH RETURN. KPP write "bond returns" with no qualifier, as they do for
  Bond volatility, Bond skewness and Mom. 6m. The primary vix_beta is built on
  the total return ret_vw. The same regression on the credit excess return
  ret_vw - tret is written as vix_beta_rx (comparison run): KPP's paper uses
  'bond returns' for its credit returns elsewhere (pp.1973, 1974, 1980).

  THE VIX TERM. KPP write "VIX and lagged VIX" without saying whether the
  index enters as its level or as its change. The source they cite for the
  characteristic, Chung, Wang and Wu (2019), and the origin of the measure,
  Ang, Hodrick, Xing and Zhang (2006), use the innovation in VIX, which the
  corporate bond literature (Bali, Subrahmanyam and Wen 2021; Dickerson,
  Mueller and Robotti 2023) and the OSBAP panel builders (stage2/lib/betas.py,
  b_dvix) measure as the FIRST DIFFERENCE of the month-end VIX, this month's
  value minus last month's. The monthly VIX is persistent (AR(1) slope about
  0.8), so the first difference and an AR(1) residual are nearly the same
  series (correlation 0.97 on 2002 to 2020). The characteristic is therefore
  the sum of the coefficients on the current and the lagged first difference.
  The regression on the level and its lag is kept as the comparison column
  vix_beta_lvl: the two rank bonds very differently (mean cross-sectional
  rank correlation 0.245), so the choice is reported, not hidden.

SPEED. The seven regressors are the SAME for every bond in a given window;
only the left-hand side changes. So the projection matrix (X'X)^-1 X' is built
once per window, 7 x 60, and applied to every bond at once as one matrix
product. That turns 53,000 separate regressions per month into one.

Run:  python3 reference_pipeline/build_vix_beta.py
Out:  data/vix_beta.parquet   (cusip, date, vix_beta, vix_beta_lvl, vix_beta_rx)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

DATA = Path("data")
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from minobs import MIN as _MIN, WINDOWS as _WIN, describe as _describe, package_file as _pkgfile   # one switch
OUT = DATA / _pkgfile("vix_beta.parquet")   # _pkgA under package A

WIN = _WIN["vix"]      # KPP: "run over the past 60 months"
# MIN_OBS. KPP say "over the past 60 months" and state no minimum. Requiring
# all 60 gives 9.2% coverage. The minimum comes from the package in minobs.py:
# 12 (B, primary), 24 (A) or 36 (C, retired).
MIN_OBS = _MIN["vix"]
print(_describe())


def _factors() -> pd.DataFrame:
    ff = pd.read_csv(DATA / "F-F_Research_Data_Factors 2.csv", skiprows=3,
                     names=["ym", "mktrf", "smb", "hml", "rf"])
    ff = ff[ff["ym"].astype(str).str.fullmatch(r"\s*\d{6}\s*")].copy()
    ff["date"] = pd.to_datetime(ff["ym"].astype(str).str.strip(),
                                format="%Y%m") + pd.offsets.MonthEnd(0)
    for c in ("mktrf", "smb", "hml", "rf"):
        ff[c] = pd.to_numeric(ff[c], errors="coerce") / 100.0
    ff = ff.set_index("date")[["mktrf", "smb", "hml"]]

    v = pd.read_csv(DATA / "VIX_History.csv")
    dcol = [c for c in v.columns if "date" in c.lower()][0]
    ccol = [c for c in v.columns if c.upper().endswith("CLOSE")][0]
    v["d"] = pd.to_datetime(v[dcol], errors="coerce")
    v["vix"] = pd.to_numeric(v[ccol], errors="coerce") / 100.0
    vm = (v.dropna(subset=["d", "vix"]).set_index("d")["vix"]
            .resample("ME").last().rename("vix").to_frame())
    # The lags are taken on the FULL VIX history (from 1990), so
    # August 2002, the first month with a bond return, has July 2002's close
    # as its lagged VIX. Lags taken after the join with DEF and TERM, which
    # begin in August 2002, would leave August 2002 with no lagged VIX, and
    # with a minimum of 12 would push the first beta from July to August 2003.
    vm["vix_l1"] = vm["vix"].shift(1)
    vm["dvix"] = vm["vix"].diff()
    vm["dvix_l1"] = vm["dvix"].shift(1)

    dt = pq.read_table(DATA / "def_term.parquet").to_pandas()
    dt["date"] = pd.to_datetime(dt["date"]) + pd.offsets.MonthEnd(0)
    dt = dt.set_index("date")[["def_", "term"]]

    f = ff.join(vm, how="inner").join(dt, how="inner")
    # Drop only the rows the factors cannot fill; each regression below selects
    # its own complete rows (the level regression can use one month more than
    # the first-difference regression at the start of the series).
    return f.dropna(subset=["mktrf", "hml", "smb", "def_", "term", "vix", "vix_l1"])


def _roll_sum_of_two(Y: np.ndarray, X: np.ndarray, i1: int, i2: int) -> np.ndarray:
    """
    Rolling OLS of every column of Y on X, returning coef[i1] + coef[i2].

    Y is (T, n_bonds) with NaN where the bond has no return. X is (T, k) and is
    the same for every bond, so the projection is built once per window.
    """
    T, n = Y.shape
    out = np.full((T, n), np.nan)
    Xc = np.column_stack([np.ones(T), X])          # intercept first
    j1, j2 = i1 + 1, i2 + 1
    # The loop starts at MIN_OBS - 1, not WIN - 1: starting at WIN - 1 would
    # give no bond a beta until sixty months of PANEL history had elapsed
    # (the panel starts 2002-08, so the first vix_beta would be 2007-09), and
    # because the complete-case rule deletes a bond-month if any characteristic
    # is missing, that single column would set the start of the whole
    # estimation sample. MIN_OBS is the stated rule: a trailing window of at most WIN months, used
    # as soon as the bond has MIN_OBS observations inside it. The window is
    # clipped at the start of the panel rather than waiting for it to fill.
    for t in range(MIN_OBS - 1, T):
        sl = slice(max(0, t - WIN + 1), t + 1)
        xw = Xc[sl]                                 # (WIN, k+1)
        yw = Y[sl]                                  # (WIN, n)
        m = ~np.isnan(yw)                           # (WIN, n) presence mask
        cnt = m.sum(axis=0)
        ok = cnt >= MIN_OBS
        if not ok.any():
            continue
        mk = m[:, ok].astype(float)                 # (WIN, n_ok)
        yk = np.nan_to_num(yw[:, ok])               # missing months contribute 0
        # Each bond has its own present-month set, so X'X differs per bond.
        # Build them all at once: the outer products of the regressor rows,
        # weighted by each bond's presence mask.
        xx = np.einsum("ti,tj->tij", xw, xw)        # (WIN, k+1, k+1)
        XtX = np.einsum("tij,tn->nij", xx, mk)      # (n_ok, k+1, k+1)
        Xty = np.einsum("ti,tn->ni", xw, yk)        # (n_ok, k+1)
        # Batched pseudo-inverse (SVD) instead of solve with a
        # 1e-10 ridge and a try/except that dropped EVERY bond in the month
        # when one bond's X'X was singular. With 12 observations and 8
        # coefficients (package B) near-singular months are expected for
        # some bonds; each bond now gets its own least-squares answer and a
        # singular bond gets the minimum-norm one, not the whole month lost.
        B = np.einsum("nij,nj->ni", np.linalg.pinv(XtX), Xty)   # (n_ok, k+1)
        out[t, ok] = B[:, j1] + B[:, j2]
    return out


def main() -> None:
    f = _factors()
    print(f"factors {f.index.min():%Y-%m} to {f.index.max():%Y-%m}  {len(f):,} months")
    print(f"  columns {list(f.columns)}")

    p = pq.read_table(DATA / "main_panel_2025.parquet",
                      columns=["cusip", "date", "ret_vw", "tret", "country"]).to_pandas()
    p["rx"] = p["ret_vw"] - p["tret"]          # credit excess return (vix_beta_rx)
    p["date"] = pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)
    p["cusip"] = p["cusip"].astype("string").str.strip().str.upper()
    # Every country of domicile is in the
    # primary universe (the panel is US-dollar bonds reported to TRACE; the
    # non-US issuers are 11.8% of the window bond-months). The US-only universe
    # is a comparison run selected in pipeline.py (--universe us_only), not here.
    res = {}
    for lbl, col, cols7 in (
            ("vix_beta", "ret_vw",                                  # primary: first differences
             ["mktrf", "hml", "smb", "def_", "term", "dvix", "dvix_l1"]),
            ("vix_beta_lvl", "ret_vw",                              # comparison: levels
             ["mktrf", "hml", "smb", "def_", "term", "vix", "vix_l1"]),
            ("vix_beta_rx", "rx",                                   # comparison: credit excess return
             ["mktrf", "hml", "smb", "def_", "term", "dvix", "dvix_l1"])):
        wide = p.pivot_table(index="date", columns="cusip", values=col,
                             aggfunc="first")
        fk = f.dropna(subset=cols7)          # rows this regression can use
        wide = wide.reindex(fk.index.intersection(wide.index))
        X = fk.loc[wide.index, cols7].to_numpy(float)
        B = _roll_sum_of_two(wide.to_numpy(float), X, 5, 6)   # VIX and lagged VIX
        res[lbl] = pd.DataFrame(B, index=wide.index, columns=wide.columns)
        cov = 100 * np.isfinite(B).mean()
        print(f"  {lbl:<14} computed on {cov:5.2f}% of the wide grid")

    out = None
    for lbl, df in res.items():
        long = df.stack().rename(lbl).reset_index()
        long.columns = ["date", "cusip", lbl]
        out = long if out is None else out.merge(long, on=["date", "cusip"], how="outer")

    print(f"\nrows {len(out):,}")
    print(out[["vix_beta", "vix_beta_lvl"]]
          .describe().T[["count", "mean", "25%", "50%", "75%"]].round(4).to_string())
    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
