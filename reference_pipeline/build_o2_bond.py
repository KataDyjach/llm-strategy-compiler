"""
Oracle 2's bond-level rows as Kelly and Pruitt (2022) built them: Oracle 2 reproduces what they did, from kp2022_public,
not what Oracle 1 does.

  jf_spr   row 18, Spread (decimal): the bond's yield minus the CRSP Fixed Term Index yield (TMYTM of the 1, 2, 5, 7, 10,
           20 and 30 year indexes, data/CRSP TREASURIES - Fixed Term Indexes.csv, at the month end) interpolated linearly at
           the bond's duration against the indexes' own durations (TMDURATN / 365), held flat beyond the shortest and the
           longest index. On their own yield and duration this reproduces their 'spread' within 1 bp on 100.00% of their
           480,106 rows (tools/kp2022_spread_recipe_2026_10_18.py). Their code calls it "not option-adjusted"
           (data/CorpBond_JF_public-1/JF2_pubdata.m, the 'spread' line). Here: OSBAP's ytm and the Macaulay duration below.
  jf_dur   row 6, Duration: the Macaulay duration md_dur x (1 + ytm / 2) (OSBAP's modified duration; semiannual
           compounding), as their 'duration' (within 1% on 93.73%, tools/kp2022_spread_on_ours_2026_10_18.py). It is also
           the duration of the DtS scaling and of the duration filter in Oracle 2, as their code's DTS = DURATION .* OAS.
  jf_mom6_spread row 25, a COMPARISON (the primary is jf_mom6_spread_cal):
           ln(jf_spr six ROWS back) - ln(jf_spr at t): the spread of the bond's sixth earlier row of
           main_panel_2025.parquet, whatever its month, as their file (their mom6mspread equals the six-rows value on all
           425,454 rows that carry it, including the 2,214 rows whose sixth earlier row is not month t-6, where the calendar
           value equals it on none: tools/kp2022_mom6mspread_rows_2026_10_18.py). Missing where either spread is at or below
           zero (their file has no mom6mspread there: 0 of 944 rows).
  jf_age   row 1, Bond age: (the month - the offering month) / 12, in years, as their 'age' (exact on 100.00% of the first
           300,000 rows of their file); the offering date from FISD (fisd_mergedissue.offering_date).
Comparison on their bond-months: tools/o2_bond_vs_kp_2026_10_18.py.
Every value dated month t is known at the end of month t; pipeline.py lags it one month like every row.

Run:  python3 reference_pipeline/build_o2_bond.py
Out:  data/o2_bond.parquet (cusip, date, jf_spr, jf_dur, jf_mom6_spread, jf_mom6_spread_cal, jf_age)
Oracle 2's row 25 is jf_mom6_spread_cal (calendar month t-6, keyed merge);
jf_mom6_spread (six rows back, below) is a comparison.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "o2_bond.parquet"
FIXED = [2000003, 2000004, 2000005, 2000006, 2000007, 2000008, 2000009]   # 1, 2, 5, 7, 10, 20, 30 years


def treasury_at_duration(ym: np.ndarray, dur: np.ndarray) -> np.ndarray:
    """The CRSP fixed-term index yield (percent) at each duration, month by month; flat beyond the ends (np.interp)."""
    t = pd.read_csv(DATA / "CRSP TREASURIES - Fixed Term Indexes.csv")
    t = t[t.KYTREASNOX.isin(FIXED)].dropna(subset=["MCALDT", "TMYTM", "TMDURATN"]).copy()
    t["ym"] = pd.to_datetime(t.MCALDT).dt.year * 100 + pd.to_datetime(t.MCALDT).dt.month
    out = np.full(len(ym), np.nan)
    for m, g in t.groupby("ym"):
        g = g.sort_values("TMDURATN")
        i = np.where(ym == m)[0]
        i = i[np.isfinite(dur[i])]
        if len(i):
            out[i] = np.interp(dur[i], g.TMDURATN.to_numpy(float) / 365.0, g.TMYTM.to_numpy(float))
    return out


def main() -> None:
    p = pq.read_table(DATA / "main_panel_2025.parquet", columns=["cusip", "date", "ytm", "md_dur"]).to_pandas()
    p["cusip"] = p["cusip"].astype("string").str.strip().str.upper()
    p["date"] = (pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    assert not p.duplicated(["cusip", "date"]).any()
    p["ym"] = p.date.dt.year * 100 + p.date.dt.month
    ytm = p["ytm"].to_numpy(float)
    p["jf_dur"] = p["md_dur"].to_numpy(float) * (1.0 + ytm / 2.0)
    tr = treasury_at_duration(p["ym"].to_numpy(), p["jf_dur"].to_numpy(float))
    p["jf_spr"] = (ytm * 100.0 - tr) / 100.0                        # decimal, like Oracle 1's oas
    # row 25, the PRIMARY: the spread of the calendar month six months earlier, by a keyed merge (jf_mom6_spread_cal).
    # The comparison jf_mom6_spread: six ROWS back within the bond, as their code, a positional shift on purpose after sorting by bond and month
    lag = p[["cusip", "date", "jf_spr"]].rename(columns={"jf_spr": "_c6"})
    lag["date"] = (lag["date"] + pd.offsets.MonthEnd(6)).dt.normalize()
    p = p.merge(lag, on=["cusip", "date"], how="left")
    p = p.sort_values(["cusip", "date"]).reset_index(drop=True)
    p["_s6"] = p.groupby("cusip", sort=False)["jf_spr"].shift(6)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (p["_s6"] > 0) & (p["jf_spr"] > 0)
        p["jf_mom6_spread"] = np.where(ok, np.log(p["_s6"].where(ok)) - np.log(p["jf_spr"].where(ok)), np.nan)
        okc = (p["_c6"] > 0) & (p["jf_spr"] > 0)
        p["jf_mom6_spread_cal"] = np.where(okc, np.log(p["_c6"].where(okc)) - np.log(p["jf_spr"].where(okc)), np.nan)
    iss = pq.read_table(DATA / "FISD_Mergent" / "fisd_mergedissue.parquet",
                        columns=["complete_cusip", "offering_date"]).to_pandas()
    iss["cusip"] = iss["complete_cusip"].astype("string").str.strip().str.upper()
    iss["off"] = pd.to_datetime(iss["offering_date"], errors="coerce")
    iss = iss.dropna(subset=["off"]).drop_duplicates("cusip")
    p = p.merge(iss[["cusip", "off"]], on="cusip", how="left")
    p["jf_age"] = ((p.date.dt.year * 12 + p.date.dt.month) - (p.off.dt.year * 12 + p.off.dt.month)) / 12.0
    out = p[["cusip", "date", "jf_spr", "jf_dur", "jf_mom6_spread", "jf_mom6_spread_cal", "jf_age"]].copy()
    for c in out.columns[2:]:
        out[c] = out[c].astype("float64")
    assert not out.duplicated(["cusip", "date"]).any()
    out.to_parquet(OUT, index=False, compression="zstd")
    w = out[(out.date >= "2003-08-01") & (out.date <= "2020-09-30")]
    print(f"wrote {OUT}: {len(out):,} bond-months; window coverage: "
          + ", ".join(f"{c} {100 * w[c].notna().mean():.2f}%" for c in out.columns[2:])
          + f"; spread at or below zero {int((w.jf_spr <= 0).sum()):,}; median spread {w.jf_spr.median():.5f}")


if __name__ == "__main__":
    main()
