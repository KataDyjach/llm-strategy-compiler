"""
Build the four KPP characteristics that are defined on MONTHLY bond returns.

The OSBAP panel ships rvol and rsk (within-month statistics of DAILY returns) and
var_90 (a 36-month statistic of monthly TOTAL returns, not daily), which are
a different object from what KPP specify in Appendix A. This module reconstructs the
KPP objects from the monthly total return ret_vw and the credit excess return
rx = ret_vw - tret.

  Bond volatility  sd of the monthly TOTAL return ret_vw over 24 months, minimum from minobs.py
  Bond skewness    skew of the monthly TOTAL return ret_vw over 60 months, minimum from minobs.py
                   (package B, primary: 12 for both; package A: 12 and 24)

  KPP Appendix A distinguishes the return basis deliberately: "Bond volatility is BOND RETURN
  volatility"; "Bond skewness is BOND RETURN skewness"; "Value-at-risk is the second lowest
  CREDIT EXCESS RETURN". So volatility and skewness use ret_vw and value-at-risk uses
  rx = ret_vw - tret.
  Value-at-risk    SECOND LOWEST monthly rx over the past 36 months, minimum from minobs.py
                   (package B, primary: 12; package A: 24, KPP Appendix A)
  Mom. 6m          KPP Appendix A: "6-2 momentum of bond returns". Five monthly TOTAL returns
                   ret_vw over months t-5..t-1 of the column dated t, SUMMED, as DNR
                   (the compounded version, prod(1 + ret_vw) - 1, as OSBAP's
                   stage2/lib/momentum.py, is the comparison column mom6_m_comp)
                   (total return for every "bond return" characteristic, credit excess
                   return for Value-at-risk only).
                   The window is the five calendar months t-5..t-1, all present, as every
                   look-back characteristic of both oracles. The version over the bond's five
                   previous OBSERVATIONS (rows with ret_vw and tret, which may span more than
                   five months, as OSBAP's code) is the comparison column mom6_m_rows
                   (mom6_m_comp_rows compounded).
                   pipeline.py shifts it one month (pipeline_lag 1), so the return of
                   month t+1 is predicted by t-5..t-1 and month t is skipped: 6-2.
                   mom6_m_lag2 (t-6..t-2 of the column date) is also written; no run
                   uses it.

Every window here is dated t and pipeline.py shifts every column by one month, so the
value dated t predicts the return of t+1. Volatility, skewness and value-at-risk end
at t; momentum ends at t-1.
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

DATA = Path("data")

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from minobs import MIN as _MIN, WINDOWS as _WIN, describe as _describe, package_file as _pkgfile   # one switch
OUT = DATA / _pkgfile("monthly_window_chars.parquet")   # _pkgA under package A

VOL_WIN, VOL_MIN = _WIN["vol"], _MIN["vol"]
SKEW_WIN, SKEW_MIN = _WIN["skew"], _MIN["skew"]
VAR_WIN, VAR_MIN = _WIN["var"], _MIN["var"]
MOM_WIN, MOM_MIN = 5, 5   # 5 months in a 6-2 window; all five required; summed
MOM_MIN_ALT = 3           # comparison column mom6_m_min3: the sum over k >= 3 months scaled by 5/k
print(_describe())


def prev_rows_sum(x: np.ndarray, grp: np.ndarray, n: int) -> np.ndarray:
    """The sum of x over the n previous ROWS of the same group (the row itself
    excluded), missing until the group has n earlier rows. x and grp in row order, each group contiguous."""
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return np.empty(0, dtype=np.float64)
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    start = np.r_[0, np.flatnonzero(np.diff(grp)) + 1]
    pos = i - np.repeat(start, np.diff(np.r_[start, len(x)]))
    out = np.full(len(x), np.nan)
    ok = pos >= n
    out[ok] = c[i[ok]] - c[i[ok] - n]
    return out


def _roll_moments(M, valid, win, minobs):
    """Rolling count, mean, m2, m3 over the last `win` columns, window ending at t."""
    X = np.where(valid, M, 0.0).astype(np.float64)
    V = valid.astype(np.float64)
    def csum(A):
        C = np.zeros((A.shape[0], A.shape[1] + 1), dtype=np.float64)
        np.cumsum(A, axis=1, out=C[:, 1:])
        return C
    Cn, C1, C2, C3 = csum(V), csum(X), csum(X ** 2), csum(X ** 3)
    lo = np.maximum(np.arange(M.shape[1] + 1) - win, 0)
    n = Cn[:, 1:] - Cn[:, lo[1:]]
    s1 = C1[:, 1:] - C1[:, lo[1:]]
    s2 = C2[:, 1:] - C2[:, lo[1:]]
    s3 = C3[:, 1:] - C3[:, lo[1:]]
    ok = n >= minobs
    n_ = np.where(ok, n, np.nan)
    mu = s1 / n_
    m2 = s2 / n_ - mu ** 2
    m3 = s3 / n_ - 3 * mu * s2 / n_ + 2 * mu ** 3
    return n_, mu, m2, m3


def compounded_window(R, valid, win, minobs, scale_to_win=False):
    """
    Compounded return over the last `win` columns, window ending at t:
    prod(1 + R) - 1 over the valid cells, computed as expm1(sum(log1p(R))).
    With scale_to_win, a window with k >= minobs valid cells is scaled to a
    win-month equivalent (win x mean log return) before compounding
    (comparison column mom6_m_min3). Cells with fewer than
    minobs valid months are NaN. R is a (bonds x months) array; NaN where
    the bond has no return.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        LR = np.where(valid, np.log1p(R.astype(np.float64)), np.nan)
    n, mu, _, _ = _roll_moments(LR, valid, win, minobs)
    return np.expm1(mu * (win if scale_to_win else n))


def main():
    p = pq.read_table(
        DATA / "main_panel_2025.parquet",
        columns=["cusip", "date", "ret_vw", "tret"],
    ).to_pandas()
    p["date"] = pd.to_datetime(p["date"])
    p["rx"] = p["ret_vw"] - p["tret"]
    p = p.dropna(subset=["ret_vw"])
    p["mo"] = p["date"].values.astype("datetime64[M]")

    months = pd.date_range(p["mo"].min(), p["mo"].max(), freq="MS").to_numpy().astype("datetime64[ns]")
    bonds = np.sort(p["cusip"].unique())
    mi = {m: i for i, m in enumerate(months)}
    bi = {b: i for i, b in enumerate(bonds)}
    r = p["cusip"].map(bi).to_numpy(dtype=np.int64)
    c = p["mo"].map(mi).to_numpy(dtype=np.int64)
    print(f"bonds {len(bonds)}  months {len(months)}  obs {len(p)}", flush=True)

    shape = (len(bonds), len(months))
    M = np.full(shape, np.nan, dtype=np.float32)          # rx, credit excess return
    M[r, c] = p["rx"].to_numpy(dtype=np.float32)
    valid_excess = ~np.isnan(M)
    R = np.full(shape, np.nan, dtype=np.float32)          # ret_vw, total bond return
    R[r, c] = p["ret_vw"].to_numpy(dtype=np.float32)

    valid = ~np.isnan(R)  # Total-return windows do not require a Treasury observation.

    def vol_skew(A):
        n_v, _, m2, _ = _roll_moments(A, valid, VOL_WIN, VOL_MIN)
        v_pop = np.sqrt(np.maximum(m2, 0.0))
        # divisor n - 1, MATLAB's std default; population sd kept as bond_vol_m_pop
        with np.errstate(invalid="ignore", divide="ignore"):
            v = v_pop * np.sqrt(n_v / (n_v - 1.0))
        n_s, _, m2s, m3s = _roll_moments(A, valid, SKEW_WIN, SKEW_MIN)
        sd = np.sqrt(np.maximum(m2s, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            g_biased = np.where(sd > 0, m3s / sd ** 3, np.nan)
            # Fisher-Pearson adjusted g1, which the n-correction makes depend on n.
            # n varies across bonds here (min SKEW_MIN, 12 under package B; max 60), so the correction is not
            # a common monotone transform and can change ranks; the two are compared in the specification.
            adj = np.sqrt(n_s * (n_s - 1.0)) / np.maximum(n_s - 2.0, 1.0)
            g_adj = g_biased * adj
        return v, g_biased, g_adj, v_pop

    vol, skew, skew_adj, vol_pop = vol_skew(R)            # PRIMARY: total bond return

    # Mom. 6m, KPP Appendix A "6-2 momentum of bond returns": the TOTAL return ret_vw,
    # SUMMED over the five months, as DNR's 'The sum of the last 6-months of bond returns minus the prior month'
    # (below); the compounded version (rolling sum of log(1 + r), exponentiated) is the comparison column mom6_m_comp.
    # A window ending at t-1 is the window ending at t, shifted right by 1 column.
    _nm, _mum, _, _ = _roll_moments(R, valid, MOM_WIN, MOM_MIN)
    _sum5 = _mum * _nm                    # over the 5 months ending at t
    mom61 = np.full_like(_sum5, np.nan)   # PRIMARY: window ends at t-1 of the column date
    mom61[:, 1:] = _sum5[:, :-1]
    cum = compounded_window(R, valid, MOM_WIN, MOM_MIN)
    mom61_comp = np.full_like(cum, np.nan)
    mom61_comp[:, 1:] = cum[:, :-1]
    mom62 = np.full_like(cum, np.nan)     # window ends at t-2 of the column date; no run uses it
    mom62[:, 2:] = cum[:, :-2]
    # comparison column: at least 3 of the 5 months, the log-return sum scaled
    # to a five-month equivalent (5 x mean log return), then compounded. Identical to
    # mom6_m where all five months exist.
    _n3, _mu3, _, _ = _roll_moments(R, valid, MOM_WIN, MOM_MIN_ALT)
    cum3 = _mu3 * MOM_WIN                 # the sum over k >= 3 months scaled to five
    mom61_min3 = np.full_like(cum3, np.nan)
    mom61_min3[:, 1:] = cum3[:, :-1]

    # value-at-risk: SECOND LOWEST rx in the last 36 months, min VAR_MIN observations (12 under package B)
    T = len(months)
    var2 = np.full(M.shape, np.nan, dtype=np.float32)
    BIG = np.float32(np.inf)
    Mbig = np.where(valid_excess, M, BIG)
    cnt = valid_excess.astype(np.int16)
    for t in range(T):
        lo = max(0, t + 1 - VAR_WIN)
        k = cnt[:, lo:t + 1].sum(axis=1)
        good = k >= VAR_MIN
        if not good.any():
            continue
        blk = Mbig[good, lo:t + 1]
        part = np.partition(blk, 1, axis=1)[:, 1]      # second smallest
        var2[good, t] = part
    # value-at-risk, COMPARISON: the interpolated 5%
    # empirical quantile of the same monthly rx over the same window and minimum,
    # so that the tail probability is 5% whatever the sample size (the second
    # lowest of 12 is the 16.7% tail, of 36 the 5.6% tail).
    # Vectorised: sort the window (invalid cells are +inf and sort last), then the
    # linear-interpolation quantile at position 0.05 (k - 1) among the k valid
    # cells, numpy's default definition. (np.nanquantile per month was too slow.)
    varq = np.full(M.shape, np.nan, dtype=np.float32)
    for t in range(T):
        lo = max(0, t + 1 - VAR_WIN)
        k = cnt[:, lo:t + 1].sum(axis=1)
        good = k >= VAR_MIN
        if not good.any():
            continue
        srt = np.sort(Mbig[good, lo:t + 1], axis=1)
        pos = 0.05 * (k[good] - 1)
        j = np.floor(pos).astype(int)
        frac = (pos - j).astype(np.float32)
        rows = np.arange(srt.shape[0])
        hi = np.minimum(j + 1, k[good] - 1)
        varq[good, t] = srt[rows, j] * (1 - frac) + srt[rows, hi] * frac
    print("windows done", flush=True)

    var2[~valid_excess] = np.nan
    varq[~valid_excess] = np.nan
    keep = valid
    # comparison run 'rows': Mom. 6m over the bond's five
    # previous observations (the valid cells, which are the rows with ret_vw and tret), in the bond-then-month order
    _bi, _ = np.where(valid_excess)
    _rv = R[valid_excess].astype(np.float64)
    legacy = valid_excess[keep]
    mom_rows = np.full(len(legacy), np.nan)
    mom_rows_comp = np.full(len(legacy), np.nan)
    mom_rows[legacy] = prev_rows_sum(_rv, _bi, MOM_WIN)                       # comparison run 'rows'
    mom_rows_comp[legacy] = np.expm1(prev_rows_sum(np.log1p(_rv), _bi, MOM_WIN))
    out = pd.DataFrame({
        "cusip": bonds[np.where(keep)[0]],
        "mo": months[np.where(keep)[1]],
        "bond_vol_m": vol[keep].astype(np.float32),
        "bond_skew_m": skew[keep].astype(np.float32),
        "bond_skew_m_adj": skew_adj[keep].astype(np.float32),
        "var_m": var2[keep],
        "var_q05_m": varq[keep],
        "mom6_m": mom61[keep].astype(np.float32),          # PRIMARY: calendar months
        "mom6_m_rows": mom_rows.astype(np.float32),        # comparison run 'rows': the five previous observations
        "mom6_m_comp": mom61_comp[keep].astype(np.float32),        # compounded, calendar months
        "mom6_m_comp_rows": mom_rows_comp.astype(np.float32),      # compounded, previous observations
        "bond_vol_m_pop": vol_pop[keep].astype(np.float32),
        "mom6_m_lag2": mom62[keep].astype(np.float32),
        "mom6_m_min3": mom61_min3[keep].astype(np.float32),
    })
    out["date"] = out["mo"].astype("datetime64[ms]")
    out = out.drop(columns=["mo"])
    out.to_parquet(OUT, index=False, compression="zstd")

    print(f"\nwrote {OUT}  rows {len(out)}")
    for col, _panel_equiv in [("bond_vol_m", "rvol"), ("bond_skew_m", "rsk"),
                             ("bond_skew_m_adj", "rsk"),
                             ("var_m", "var_95"), ("mom6_m", "mom6_1"), ("mom6_m_rows", "mom6_1"),
                             ("mom6_m_lag2", "mom6_1"), ("mom6_m_min3", "mom6_1")]:
        s = out[col]
        print(f"  {col:<13} non-null {100*s.notna().mean():5.1f}%  "
              f"median {s.median():9.5f}  p1 {s.quantile(.01):9.5f}  p99 {s.quantile(.99):9.5f}")


if __name__ == "__main__":
    main()
