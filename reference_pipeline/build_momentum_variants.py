"""
Comparison columns for the momentum and window decomposition: the number of months in the momentum window, the credit
excess return instead of the total bond return, and summing instead of compounding.

The primary's Mom. 6m is the SUM of the total returns ret_vw over the five months t-5..t-1 of the column dated t, all
months required, so the variant equal to the primary is s5s; c5s, c6s, c5n, c6n and x5s differ from the primary in their
own change AND in compounding. Rows 13 and 14 are rebuilt from each variant exactly as build_momentum_derived.py builds
them from mom6_m (minus the face-value-weighted FF17 industry mean; times the rating), because the resolution layer
requires them to share row 12's construction.

  tag   months of the column dated t   return                   aggregation   what it isolates
  c5s   t-5..t-1  (5, month t skipped)  total ret_vw            compounded    the compounded five-month window
  c6s   t-6..t-1  (6, month t skipped)  total                   compounded    six months instead of five
  c5n   t-4..t    (5, month t included) total                   compounded    no skipped month, five months
  c6n   t-5..t    (6, month t included) total                   compounded    no skip and six months (T's window)
  x5s   t-5..t-1                        credit excess rx        compounded    the return type
  s5s   t-5..t-1                        total                   SUMMED        the primary (check: equals mom6_m)

Window rows with the credit excess return in place of the total return, everything else as the primary
(KPP's windows; minimum from minobs.py):
  bond_vol_x   row 27: SAMPLE sd of rx over 24 months, at least 12
  bond_skew_x  row 24: population skewness m3 / m2^1.5 of rx over 60 months, at least 12
(Value-at-risk, row 28, already uses the credit excess return.)

Every column is dated t like monthly_window_chars.parquet; pipeline.py lags it one month.
Checks printed at the end: c5s against mom6_m, the rebuilt rows 13 and 14 of c5s against momentum_derived.parquet, and
the window code on the total return against bond_vol_m and bond_skew_m.

Run:  python3 reference_pipeline/build_momentum_variants.py
Out:  data/momentum_variants.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_monthly_chars import _roll_moments, compounded_window, VOL_WIN, VOL_MIN, SKEW_WIN, SKEW_MIN  # noqa: E402

DATA = Path("data")
OUT = DATA / "momentum_variants.parquet"
MOM_TAGS = ("c5s", "c6s", "c5n", "c6n", "x5s", "s5s")


from build_industry_dated import dated_industry   # dated Fama-French industries

def demean_fast(df: pd.DataFrame, grp: str, val: str, wt: str) -> pd.Series:
    """The face-value-weighted demeaning of build_momentum_derived._demean (weights clip(0) + 1e-12),
    with group sums instead of a per-group apply. Rows missing val, grp or wt give NaN."""
    ok = df[val].notna() & df[grp].notna() & df[wt].notna()
    d = df.loc[ok, ["date", grp, val, wt]]
    w = d[wt].clip(lower=0) + 1e-12
    keys = [d["date"], d[grp]]
    mu = (w * d[val]).groupby(keys).transform("sum") / w.groupby(keys).transform("sum")
    out = pd.Series(np.nan, index=df.index)
    out.loc[d.index] = (d[val] - mu).to_numpy()
    return out


def shift_right(A: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(A, np.nan)
    if k == 0:
        return A.copy()
    out[:, k:] = A[:, :-k]
    return out


def main() -> None:
    p = pq.read_table(DATA / "main_panel_2025.parquet", columns=["cusip", "date", "ret_vw", "tret"]).to_pandas()
    p["date"] = pd.to_datetime(p["date"])
    p["rx"] = p["ret_vw"] - p["tret"]
    p = p.dropna(subset=["rx", "ret_vw"])          # the same base rows as build_monthly_chars.py
    p["mo"] = p["date"].values.astype("datetime64[M]")
    months = np.sort(p["mo"].unique())
    bonds = np.sort(p["cusip"].unique())
    r = p["cusip"].map({b: i for i, b in enumerate(bonds)}).to_numpy(np.int64)
    c = p["mo"].map({m: i for i, m in enumerate(months)}).to_numpy(np.int64)
    shape = (len(bonds), len(months))
    R = np.full(shape, np.nan, np.float32)
    R[r, c] = p["ret_vw"].to_numpy(np.float32)
    X = np.full(shape, np.nan, np.float32)
    X[r, c] = p["rx"].to_numpy(np.float32)
    valid = ~np.isnan(R)
    print(f"bonds {len(bonds):,}  months {len(months)}  obs {len(p):,}", flush=True)

    def summed(A, win):
        n, mu, _, _ = _roll_moments(A, valid, win, win)
        return mu * n

    def vol_skew(A):
        n_v, _, m2, _ = _roll_moments(A, valid, VOL_WIN, VOL_MIN)
        # divisor n - 1, as build_monthly_chars.py
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.sqrt(np.maximum(m2 * n_v / np.where(n_v > 1, n_v - 1, np.nan), 0.0))[r, c]
        del m2
        _, _, m2s, m3s = _roll_moments(A, valid, SKEW_WIN, SKEW_MIN)
        sd = np.sqrt(np.maximum(m2s, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            k = np.where(sd > 0, m3s / sd ** 3, np.nan)[r, c]
        return v, k

    out = p[["cusip", "date"]].copy().reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"]) + pd.offsets.MonthEnd(0)
    out["cusip"] = out["cusip"].astype("string").str.strip().str.upper()
    recipes = {
        "c5s": lambda: shift_right(compounded_window(R, valid, 5, 5), 1),
        "c6s": lambda: shift_right(compounded_window(R, valid, 6, 6), 1),
        "c5n": lambda: compounded_window(R, valid, 5, 5),
        "c6n": lambda: compounded_window(R, valid, 6, 6),
        "x5s": lambda: shift_right(compounded_window(X, valid, 5, 5), 1),
        "s5s": lambda: shift_right(summed(R, 5), 1),
    }
    import gc
    for t, f in recipes.items():          # one at a time: the full grid is 14 million cells
        A = f()
        out[f"mom6_{t}"] = A[r, c].astype(np.float32)
        del A
        gc.collect()
        print(f"  mom6_{t} done", flush=True)
    vx, kx = vol_skew(X)
    out["bond_vol_x"], out["bond_skew_x"] = vx.astype(np.float32), kx.astype(np.float32)
    vr, kr = vol_skew(R)
    chk = {"bond_vol_r": vr.astype(np.float32), "bond_skew_r": kr.astype(np.float32)}
    # Release the grids. Rebinding rather than del: the recipe lambdas above close over R, X and valid, and ruff
    # (F821) reads a del in the enclosing function as leaving them undefined.
    X = R = valid = None
    del vx, kx, vr, kr
    gc.collect()

    # rows 13 and 14 on the main panel's rows, as build_momentum_derived.py does
    q = pq.read_table(DATA / "main_panel_2025.parquet", columns=["cusip", "date", "ff17num", "fce_val"]).to_pandas()
    q["date"] = pd.to_datetime(q["date"]) + pd.offsets.MonthEnd(0)
    q["cusip"] = q["cusip"].astype("string").str.strip().str.upper()
    q = dated_industry(q)            # not OSBAP's undated FISD industry
    fc = pq.read_table(DATA / "fisd_chars.parquet", columns=["cusip", "date", "rating"]).to_pandas()
    fc["date"] = pd.to_datetime(fc["date"]) + pd.offsets.MonthEnd(0)
    fc["cusip"] = fc["cusip"].astype("string").str.strip().str.upper()
    q = q.merge(fc, on=["cusip", "date"], how="left")
    q = q.merge(out, on=["cusip", "date"], how="left").reset_index(drop=True)
    for t in MOM_TAGS:
        q[f"mom6_ind_{t}"] = demean_fast(q, "ff17num", f"mom6_{t}", "fce_val")      # FF17
        q[f"mom6_rat_{t}"] = q[f"mom6_{t}"] * q["rating"]
    keep = ["cusip", "date"] + [f"{k}_{t}" for t in MOM_TAGS for k in ("mom6", "mom6_ind", "mom6_rat")] + ["bond_vol_x", "bond_skew_x"]
    res = q[keep].copy()
    num = keep[2:]
    res[num] = res[num].astype(np.float32)

    # ---- checks against the primary's own files
    mw = pd.read_parquet(DATA / "monthly_window_chars.parquet", columns=["cusip", "date", "mom6_m", "bond_vol_m", "bond_skew_m"])
    mw["date"] = pd.to_datetime(mw["date"]) + pd.offsets.MonthEnd(0)
    mw["cusip"] = mw["cusip"].astype("string").str.strip().str.upper()
    md = pd.read_parquet(DATA / "momentum_derived.parquet", columns=["cusip", "date", "mom6_ind", "mom6_rat"])
    md["date"] = pd.to_datetime(md["date"]) + pd.offsets.MonthEnd(0)
    md["cusip"] = md["cusip"].astype("string").str.strip().str.upper()
    o2 = out.assign(**chk).merge(mw, on=["cusip", "date"])
    r2 = res.merge(md, on=["cusip", "date"])
    print("\nchecks (share equal to 1e-6 where both exist; and where exactly one of the two exists):")
    for a, b, d in [("mom6_s5s", "mom6_m", o2), ("bond_vol_r", "bond_vol_m", o2), ("bond_skew_r", "bond_skew_m", o2),
                    ("mom6_ind_s5s", "mom6_ind", r2), ("mom6_rat_s5s", "mom6_rat", r2)]:
        both = d[a].notna() & d[b].notna()
        one = d[a].notna() ^ d[b].notna()
        eqs = (np.abs(d.loc[both, a].astype(float) - d.loc[both, b].astype(float)) <= 1e-6).mean()
        print(f"  {a:<14s} vs {b:<12s} both {int(both.sum()):>9,}  equal {100 * eqs:8.4f}%   only one present {int(one.sum()):,}", flush=True)
    print("\ncoverage (share of rows with a value):")
    print((res[num].notna().mean() * 100).round(2).to_string())
    res.to_parquet(OUT, index=False, compression="zstd")
    print(f"\nwrote {OUT}  rows {len(res):,}")


if __name__ == "__main__":
    main()
