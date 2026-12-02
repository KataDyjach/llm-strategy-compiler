"""Dated Fama-French 17 and 30 industries of each bond-month. The builders of the
industry-demeaned momentum columns replace OSBAP's ff17num and ff30num by these (dated_industry below). OSBAP's ff17num and ff30num come from FISD's issuer sic_code, a snapshot (the issuer's current code applied to every
month; ff17num never changes within any of 53,389 bonds, tools/ff17_constancy_2026_11_03.py).

The dated code of a bond-month, in the order of Jensen, Kelly and Pedersen's code (data/jkp_data main.sas lines 49 to 54, 'Prefer
COMPUSTAT to CRSP') and Ken French's industry portfolios: the issuer's Compustat historical SIC (sich) of its latest fiscal year
ending at least 6 months before the month (the availability of the annual accounts; Ken French assigns at the end of
June of year t with the code of the fiscal year ending in t-1) (the firm from data/bond_firm_link.parquet, gvkey of the month), else CRSP's SICCD of the linked
security (permno of the month) in that month. A bond-month with neither code has no industry (NaN), so it enters no industry mean.
The SIC ranges are Ken French's (Siccodes17.txt, Siccodes30.txt, downloaded 3 Nov 2026 to data/_build/ff_industry_2026-11-03/);
a code inside no range goes to the scheme's 'Other' (17 and 30), as OSBAP does (stage1/helper_functions.py line 4381).
Output: data/industry_dated.parquet (cusip, date, sic_dated, sic_source, ff17_dated, ff30_dated).
Run: python3 reference_pipeline/build_industry_dated.py"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FF = DATA / "_build" / "ff_industry_2026-11-03"
OUT = DATA / "industry_dated.parquet"


def ff_ranges(path: Path) -> list[tuple[int, int, int]]:
    rng, cur = [], None
    for line in path.read_text(errors="replace").splitlines():
        r = re.match(r"\s*(\d{4})-(\d{4})", line)
        m = re.match(r"\s*(\d+)\s+\S", line)
        if r:
            rng.append((int(r.group(1)), int(r.group(2)), cur))
        elif m:
            cur = int(m.group(1))
    return rng


def to_ff(sic: pd.Series, rng: list[tuple[int, int, int]], other: int) -> np.ndarray:
    s = sic.to_numpy(dtype=float)
    out = np.full(s.shape, float(other))
    for a, b, c in rng:
        out[(s >= a) & (s <= b)] = c
    out[np.isnan(s)] = np.nan
    return out


def main() -> None:
    p = pd.read_parquet(DATA / "main_panel_2025.parquet", columns=["cusip", "date"])
    p["date"] = pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)
    lk = pd.read_parquet(DATA / "bond_firm_link.parquet", columns=["cusip", "date", "gvkey", "permno"])
    lk["date"] = pd.to_datetime(lk["date"]) + pd.offsets.MonthEnd(0)
    assert not lk.duplicated(["cusip", "date"]).any()
    p = p.merge(lk, on=["cusip", "date"], how="left", validate="one_to_one")
    cols = ["GVKEY", "datadate", "sich"]
    a = pd.concat([pd.read_csv(DATA / f, usecols=lambda c: c in cols) for f in
                   ["CRSP:Compustat Merged - Fundamentals Annual(vol3).csv", "CCM Fundamentals Annual(D1_44_GVKEY).csv"]])
    a["datadate"] = pd.to_datetime(a["datadate"], errors="coerce") + pd.offsets.MonthEnd(0)
    a["sich"] = pd.to_numeric(a["sich"], errors="coerce")
    a = (a.dropna(subset=["sich", "datadate"]).sort_values("datadate").drop_duplicates(["GVKEY", "datadate"], keep="last")
          .rename(columns={"GVKEY": "gvkey"}))
    # usable from 6 months after the fiscal year end, as every annual accounting item (build_accounting_chars.py)
    a["dd"] = a["datadate"] + pd.offsets.MonthEnd(6)
    a = a.drop(columns=["datadate"])
    a["gvkey"] = a["gvkey"].astype(float)
    q = p[p.gvkey.notna()].copy()
    q["gvkey"] = q["gvkey"].astype(float)
    q = pd.merge_asof(q.sort_values("date"), a.sort_values("dd"), left_on="date", right_on="dd", by="gvkey", direction="backward")
    files = [DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"] + sorted(DATA.glob("Monthly Stock File(*).csv"))
    m = pd.concat([pd.read_csv(f, usecols=lambda c: c in ("PERMNO", "SICCD", "MthCalDt")) for f in files])
    m["date"] = pd.to_datetime(m["MthCalDt"], errors="coerce") + pd.offsets.MonthEnd(0)
    m["SICCD"] = pd.to_numeric(m["SICCD"], errors="coerce").where(lambda s: s > 0)
    m = m.dropna(subset=["SICCD"]).drop_duplicates(["PERMNO", "date"]).rename(columns={"PERMNO": "permno"})
    p = p.merge(q[["cusip", "date", "sich"]], on=["cusip", "date"], how="left")
    p = p.merge(m[["permno", "date", "SICCD"]], on=["permno", "date"], how="left")
    p["sic_dated"] = p["sich"].fillna(p["SICCD"])
    p["sic_source"] = np.where(p["sich"].notna(), "compustat_sich", np.where(p["SICCD"].notna(), "crsp_siccd", "none"))
    p["ff17_dated"] = to_ff(p["sic_dated"], ff_ranges(FF / "Siccodes17.txt"), 17)
    p["ff30_dated"] = to_ff(p["sic_dated"], ff_ranges(FF / "Siccodes30.txt"), 30)
    print(p["sic_source"].value_counts().to_dict())
    p[["cusip", "date", "sic_dated", "sic_source", "ff17_dated", "ff30_dated"]].to_parquet(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(p):,} bond-months")


def dated_industry(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the columns ff17num and ff30num of df (keys cusip, already stripped and upper-cased, and date at month end) by the
    dated industries of data/industry_dated.parquet; a bond-month with no dated code gets NaN and enters no industry mean."""
    d = pd.read_parquet(OUT, columns=["cusip", "date", "ff17_dated", "ff30_dated"])
    d["cusip"] = d["cusip"].astype("string").str.strip().str.upper()
    d["date"] = (pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    key = df[["cusip", "date"]].assign(date=(pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)).dt.normalize())
    m = key.merge(d, on=["cusip", "date"], how="left", validate="many_to_one")
    assert len(m) == len(df)
    for col, new in (("ff17num", "ff17_dated"), ("ff30num", "ff30_dated")):
        if col in df.columns:
            df[col] = m[new].to_numpy()
    print(f"  dated industry (decision IND a): ff17 present on {int(m.ff17_dated.notna().sum()):,} of {len(m):,} bond-months")
    return df


if __name__ == "__main__":
    main()
