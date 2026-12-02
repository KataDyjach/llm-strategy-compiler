"""The duration-matched Treasury hedge at the FORMATION month's duration.

OSBAP's shipped hedge `tret` of month t+1 interpolates the CRSP fixed-term Treasury returns of month t+1 at the bond's
modified duration at the END of month t+1 (data/trace-data-pipeline repo/stage2/steps/step1_returns.py lines 43 to 60:
mod_dur of the row itself, rounded to 2 decimals; lib/treasury.py interpolate_tret). ICE sets the hedge 'At the beginning
of each month (i.e., the last calendar day of the preceding month)' (Bond_Index_Methodologies.pdf p.37); van Binsbergen,
Nozawa and Schwert date the hedge weights at t for the return of t+1 (Duration-Based Valuation of Corporate Bonds.pdf
p.10, equation 4). This builder recomputes the hedge of month t+1 with the same Treasury curve of month t+1 and the same
interpolation, at the bond's unadjusted modified duration (md_dur_mmn) at the end of the previous calendar month t.

Inputs (all on disk): data/main_panel_2025.parquet (cusip, date, tret), data/mmn_price_based_signals_2025.parquet
(cusip, date, md_dur_mmn), data/"CRSP TREASURIES - Fixed Term Indexes.csv" (the seven nominal fixed-term indexes,
TMRETADJ in percent), data/"F-F_Research_Data_Factors 2.csv" (RF, the 1/12-year tenor, as OSBAP's treasury.py).

Check before writing: the same interpolation at the SAME month's duration must reproduce the shipped tret (absolute
difference below 1e-7) on at least 99.9 per cent of the bond-months that carry it, else the build stops.

Output: data/tret_formation.parquet with cusip, date, tret (shipped), tret_rebuilt (same month's duration), md_dur_prev
(the previous calendar month's md_dur_mmn) and tret_f (the hedge at md_dur_prev); pipeline.py --hedge formation (the
primary) uses tret_f as tret.
Run: python3 reference_pipeline/build_tret_formation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "tret_formation.parquet"
TREAS = DATA / "CRSP TREASURIES - Fixed Term Indexes.csv"
FF = DATA / "F-F_Research_Data_Factors 2.csv"
TERMS = [1 / 12, 1, 2, 5, 7, 10, 20, 30]
MATCH_TOL, MATCH_MIN = 1e-7, 0.999


def treasury_wide() -> pd.DataFrame:
    """Month-end x tenor monthly returns (decimal): the CRSP fixed-term nominal indexes and Fama-French RF at 1/12."""
    t = pd.read_csv(TREAS).dropna(subset=["TMRETADJ", "MCALDT"])
    lab = t["TTERMLBL"].str.extract(r"Fixed Term Index - (\d+)-Year \(Nominal\)", expand=False)
    t = t[lab.notna()].assign(term=lab[lab.notna()].astype(int))
    assert sorted(t["term"].unique().tolist()) == [1, 2, 5, 7, 10, 20, 30], t["term"].unique()
    t["date"] = pd.to_datetime(t["MCALDT"]) + pd.offsets.MonthEnd(0)
    t["ret"] = t["TMRETADJ"] / 100
    ff = pd.read_csv(FF, skiprows=3, names=["ym", "mkt", "smb", "hml", "rf"], dtype=str)
    ff["ym"] = ff["ym"].str.strip()
    ff = ff[ff["ym"].str.fullmatch(r"\d{6}").fillna(False)]          # the monthly block only, not the annual one
    ff = pd.DataFrame({"date": pd.to_datetime(ff["ym"], format="%Y%m") + pd.offsets.MonthEnd(0),
                       "term": 1 / 12, "ret": pd.to_numeric(ff["rf"]) / 100})
    long = pd.concat([t[["date", "term", "ret"]], ff], ignore_index=True)
    w = long.pivot_table(index="date", columns="term", values="ret")
    return w[[c for c in TERMS if c in w.columns]]


def interpolate(date: pd.Series, mod_dur: np.ndarray, wide: pd.DataFrame) -> np.ndarray:
    """OSBAP's interpolate_tret (lib/treasury.py lines 86 to 140), vectorised over rows: flat below the shortest and above
    the longest tenor, linear in between, one-sided where a bracket is missing."""
    terms = np.asarray(wide.columns, dtype=float)
    tr = wide.reindex(pd.DatetimeIndex(date)).to_numpy(dtype=float)
    md = np.asarray(mod_dur, dtype=float)
    out = np.full(md.shape, np.nan)
    ok = ~np.isnan(md) & ~np.all(np.isnan(tr), axis=1)
    lo, hi = ok & (md <= terms[0]), ok & (md >= terms[-1])
    out[lo], out[hi] = tr[lo, 0], tr[hi, -1]
    mid = ok & ~lo & ~hi
    up = np.searchsorted(terms, md[mid], side="right")
    dn = up - 1
    r = np.arange(mid.sum())
    a, b = tr[mid][r, dn], tr[mid][r, up]
    w = (md[mid] - terms[dn]) / (terms[up] - terms[dn])
    v = np.where(~np.isnan(a) & ~np.isnan(b), a + w * (b - a), np.where(np.isnan(b), a, b))
    out[mid] = v
    return out


def main() -> None:
    wide = treasury_wide()
    p = pq.read_table(DATA / "main_panel_2025.parquet", columns=["cusip", "date", "tret"]).to_pandas()
    d = pq.read_table(DATA / "mmn_price_based_signals_2025.parquet", columns=["cusip", "date", "md_dur_mmn"]).to_pandas()
    assert not p.duplicated(["cusip", "date"]).any() and not d.duplicated(["cusip", "date"]).any()
    p = p.merge(d, on=["cusip", "date"], how="left", validate="one_to_one")
    me = pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)
    # the duration rounded to 2 decimals in its own float32 type, as OSBAP (step1_returns.py line 50)
    p["tret_rebuilt"] = interpolate(me, p["md_dur_mmn"].astype("float32").round(2).to_numpy(), wide)
    have = p["tret"].notna()
    match = (p.loc[have, "tret_rebuilt"] - p.loc[have, "tret"]).abs() < MATCH_TOL
    share = float(match.mean())
    print(f"bond-months {len(p):,}; shipped tret on {int(have.sum()):,}; rebuilt within {MATCH_TOL:g} on "
          f"{int(match.sum()):,} ({100 * share:.4f}%)")
    if share < MATCH_MIN:
        sys.exit(f"the rebuilt hedge reproduces the shipped tret on only {100 * share:.4f}% (< {100 * MATCH_MIN}%): stop")
    prev = d.assign(ym=(pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)).dt.to_period("M") + 1)[
        ["cusip", "ym", "md_dur_mmn"]].rename(columns={"md_dur_mmn": "md_dur_prev"})
    p["ym"] = me.dt.to_period("M")
    p = p.merge(prev, on=["cusip", "ym"], how="left", validate="one_to_one")
    p["tret_f"] = interpolate(me, p["md_dur_prev"].astype("float32").round(2).to_numpy(), wide)
    both = p["tret"].notna() & p["tret_f"].notna()
    dif = (p.loc[both, "tret_f"] - p.loc[both, "tret"]) * 1e4
    print(f"tret_f on {int(p.tret_f.notna().sum()):,} bond-months (shipped tret on {int(have.sum()):,}); "
          f"both on {int(both.sum()):,}: tret_f minus tret in basis points, mean {dif.mean():+.4f}, "
          f"mean absolute {dif.abs().mean():.4f}, 99th percentile absolute {dif.abs().quantile(0.99):.4f}")
    print(f"shipped tret but no previous-month duration: {int((have & p.tret_f.isna()).sum()):,}; "
          f"tret_f but no shipped tret: {int((~have & p.tret_f.notna()).sum()):,}")
    p[["cusip", "date", "tret", "tret_rebuilt", "md_dur_prev", "tret_f"]].to_parquet(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
