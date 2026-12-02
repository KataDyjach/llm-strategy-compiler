"""
Comparison columns: Kelly and Pruitt (2022)'s actual constructions on our panel, beside
the primary that follows KPP's words.

What their file does (data/kp2022_public/corp_jkp_mergedv2.csv, measured by
tools/kp2022_checks_2026_10_06.py and tools/kp2022_inspect_2026_10_07.py; logs in
data/_build/): every return-based characteristic is built on the WINSORISED CREDIT
EXCESS RETURN retexcwins, and the model's return is its next-month value.
  winsorisation  retexc clipped at two fixed bounds, -0.2392 and 0.2059, which sit at
                 the 0.052 and 99.948 percentiles of the file: 247 + 246 of 473,496
                 rows changed; clipping at those bounds reproduces every row.
  Mom. 6m        SUM of retexcwins over months t-5..t of the row dated t (equal on all 422,511 rows
                 where the six months are in the file; 422,511 of 422,655 rows, the other 144 lacking one
                 of the six months in the posted file): no skipped month. Their file needs ALL 6 months
                 (which rows carry mom6 is reproduced on 99.97% by 'all 6', 92.84% by 'at least 3'), so
                 MOM_MIN = 6 (line 67).
  Bond vol.      sample sd (ddof 1) of retexcwins over 36 months ending t, min 12 (99.00%)
  Bond skewness  population skewness m3 / m2^1.5 over 36 months ending t, min 12 (98.99%)
  Value-at-risk  MATLAB quantile(x, 0.05) over 36 months ending t, min 12 (99.00%)
Tag 'raw' = no clipping; mom6_kpskip_<tag> = the same sum over t-5..t-1
(five months, all required), with rows 13 and 14 from it (pipeline.py --kp2022-mom-skip).
Rows 13 and 14 are transforms of row 12 (the resolution layer: they must share its pairing),
so they are rebuilt from the KP2022 momentum exactly as build_momentum_derived.py
builds them from mom6_m: face-value-weighted FF30 demeaning, and times the rating.

On our panel the two bounds are the pooled percentiles of rx = ret_vw - tret over
every bond-month dated up to Sep 2020 (the end of their file), at the tail share
named by the suffix:
  _w005  0.05 / 99.95 percent, their tail share (the recommended comparison)
  _w1 1 / 99 percent, a further comparison
  _wkp   their two numbers themselves, -0.239190814651964 and 0.205912623597789, as
         fixed bounds (on our panel they sit further inside the tails than on theirs)
Pooled full-sample bounds use later data to clip earlier returns, as their file does;
this is their construction, not a forecasting rule.

Every column is dated t like monthly_window_chars.parquet, and pipeline.py shifts it
one month, so the value dated t predicts the return of t+1; rx_<tag> is the return
itself and is NOT shifted (pipeline.py --kp2022-constructions).

Run:  python3 reference_pipeline/build_kp2022_chars.py
Out:  data/kp2022_chars.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_momentum_derived import _demean  # noqa: E402

DATA = Path("data")
OUT = DATA / "kp2022_chars.parquet"
TAILS = {"w005": 0.0005, "w1": 0.01, "wkp": None, "raw": "none"}   # raw: no clipping
KP_BOUNDS = (-0.239190814651964, 0.205912623597789)   # min and max of retexcwins in their file
BOUND_END = pd.Timestamp("2020-09-30")
MOM_WIN, MOM_MIN = 6, 6   # all six months required, as their file
WIN, MIN = 36, 12


from build_industry_dated import dated_industry   # dated Fama-French industries

def rolling_sum(A: np.ndarray, valid: np.ndarray, win: int, minobs: int) -> np.ndarray:
    """bonds x months; sum over the last `win` calendar months ending at t, needing minobs."""
    X = np.where(valid, A, 0.0)
    C = np.concatenate([np.zeros((A.shape[0], 1)), np.cumsum(X, axis=1)], axis=1)
    N = np.concatenate([np.zeros((A.shape[0], 1)), np.cumsum(valid, axis=1)], axis=1)
    lo = np.maximum(np.arange(1, A.shape[1] + 1) - win, 0)
    s = C[:, 1:] - C[:, lo]
    n = N[:, 1:] - N[:, lo]
    return np.where(n >= minobs, s, np.nan)


def window_stats(A: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sd (ddof 1), population skewness and MATLAB quantile(x, 0.05) over 36 months ending t, min 12."""
    T = A.shape[1]
    sd = np.full(A.shape, np.nan)
    sk = np.full(A.shape, np.nan)
    q = np.full(A.shape, np.nan)
    BIG = np.inf
    for t in range(T):
        lo = max(0, t + 1 - WIN)
        W = A[:, lo:t + 1]
        V = valid[:, lo:t + 1]
        k = V.sum(axis=1)
        g = k >= MIN
        if not g.any():
            continue
        Wg, Vg, kg = W[g], V[g], k[g].astype(float)
        mu = np.where(Vg, Wg, 0.0).sum(axis=1) / kg
        D = np.where(Vg, Wg - mu[:, None], 0.0)
        m2 = (D ** 2).sum(axis=1) / kg
        m3 = (D ** 3).sum(axis=1) / kg
        sd[g, t] = np.sqrt(m2 * kg / (kg - 1.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            sk[g, t] = np.where(m2 > 0, m3 / m2 ** 1.5, np.nan)
        S = np.sort(np.where(Vg, Wg, BIG), axis=1)
        pos = 0.05 * kg + 0.5                      # MATLAB: sorted value i sits at (i - 0.5) / k
        j = np.floor(pos).astype(int)              # 1-based index of the lower neighbour
        fr = pos - j
        rows = np.arange(S.shape[0])
        lower = S[rows, np.clip(j - 1, 0, None)]
        upper = S[rows, np.minimum(j, kg.astype(int) - 1)]
        q[g, t] = np.where(pos < 1.0, S[:, 0], lower * (1.0 - fr) + upper * fr)
    return sd, sk, q


def main() -> None:
    p = pq.read_table(DATA / "main_panel_2025.parquet",
                      columns=["cusip", "date", "ret_vw", "tret", "ff30num", "fce_val"]).to_pandas()
    p["date"] = pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)
    p["cusip"] = p["cusip"].astype("string").str.strip().str.upper()
    p = dated_industry(p)            # not OSBAP's undated FISD industry
    # the hedge at the formation month's duration (reference_pipeline/build_tret_formation.py)
    _tf = pq.read_table(DATA / "tret_formation.parquet", columns=["cusip", "date", "tret_f"]).to_pandas()
    _tf["date"] = pd.to_datetime(_tf["date"]) + pd.offsets.MonthEnd(0)
    _tf["cusip"] = _tf["cusip"].astype("string").str.strip().str.upper()
    p = p.merge(_tf, on=["cusip", "date"], how="left", validate="one_to_one")
    p["tret"] = p.pop("tret_f")
    p["rx"] = p["ret_vw"] - p["tret"]
    p = p.dropna(subset=["rx"]).reset_index(drop=True)
    fc = pq.read_table(DATA / "fisd_chars.parquet", columns=["cusip", "date", "rating"]).to_pandas()
    fc["date"] = pd.to_datetime(fc["date"]) + pd.offsets.MonthEnd(0)
    fc["cusip"] = fc["cusip"].astype("string").str.strip().str.upper()
    p = p.merge(fc, on=["cusip", "date"], how="left")
    assert not p.duplicated(["cusip", "date"]).any()

    mo = p["date"].dt.year * 12 + p["date"].dt.month - 1
    months = np.arange(mo.min(), mo.max() + 1)                 # complete calendar grid
    bonds = np.sort(p["cusip"].unique())
    r = pd.Index(bonds).get_indexer(p["cusip"])
    c = (mo - mo.min()).to_numpy()
    print(f"bond-months {len(p):,}  bonds {len(bonds):,}  calendar months {len(months)}", flush=True)

    base = p.loc[p["date"] <= BOUND_END, "rx"]
    out = p[["cusip", "date"]].copy()
    for tag, tail in TAILS.items():
        if tail == "none":
            lo_b, hi_b = -np.inf, np.inf
        else:
            lo_b, hi_b = KP_BOUNDS if tail is None else (float(base.quantile(tail)), float(base.quantile(1.0 - tail)))
        rxw = p["rx"].clip(lo_b, hi_b)
        nclip = int(((p["rx"] < lo_b) | (p["rx"] > hi_b)).sum())
        print(f"[{tag}] bounds {lo_b:.5f} {hi_b:.5f} from {len(base):,} bond-months to {BOUND_END:%Y-%m}; "
              f"clipped {nclip:,} of {len(p):,} ({100 * nclip / len(p):.3f}%)", flush=True)
        A = np.full((len(bonds), len(months)), np.nan)
        A[r, c] = rxw.to_numpy()
        valid = np.isfinite(A)
        mom = rolling_sum(A, valid, MOM_WIN, MOM_MIN)
        _m5 = rolling_sum(A, valid, 5, 5)                 # t-5..t-1, all five
        mskip = np.full_like(_m5, np.nan)
        mskip[:, 1:] = _m5[:, :-1]
        del _m5
        sd, sk, q = window_stats(A, valid)
        out[f"rx_{tag}"] = rxw.to_numpy()
        out[f"mom6_kp_{tag}"] = mom[r, c]
        out[f"mom6_kpskip_{tag}"] = mskip[r, c]
        out[f"bond_vol_kp_{tag}"] = sd[r, c]
        out[f"bond_skew_kp_{tag}"] = sk[r, c]
        out[f"var_kp_{tag}"] = q[r, c]
        del A, valid, mom, mskip, sd, sk, q
        tmp = pd.concat([out[["date", f"mom6_kp_{tag}"]], p[["ff30num", "fce_val"]]], axis=1)
        out[f"mom6_ind_kp_{tag}"] = _demean(tmp, "ff30num", f"mom6_kp_{tag}", "fce_val").to_numpy()
        out[f"mom6_rat_kp_{tag}"] = out[f"mom6_kp_{tag}"] * p["rating"]
        tmp = pd.concat([out[["date", f"mom6_kpskip_{tag}"]], p[["ff30num", "fce_val"]]], axis=1)
        out[f"mom6_ind_kpskip_{tag}"] = _demean(tmp, "ff30num", f"mom6_kpskip_{tag}", "fce_val").to_numpy()
        out[f"mom6_rat_kpskip_{tag}"] = out[f"mom6_kpskip_{tag}"] * p["rating"]
        print(f"[{tag}] windows done", flush=True)

    num = [x for x in out.columns if x not in ("cusip", "date")]
    out[num] = out[num].astype(np.float32)
    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"\nwrote {OUT}  rows {len(out):,}")
    print(out[num].describe().T[["count", "mean", "50%", "min", "max"]].round(5).to_string())


if __name__ == "__main__":
    main()
