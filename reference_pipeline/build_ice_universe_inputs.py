"""
Inputs of the ICE universe switches (pipeline.py --ice).

For every bond (cusip) and formation month t it records, at two dates, the month end of t and ICE's lock-out date of t:
  rating_spm  S&P issue rating, else Moody's, on the 1 to 22 scale (KPP's Rating, built as build_fisd_chars.py builds it)
  comp        ICE's composite rating: the simple average of the Moody's, S&P and Fitch ratings that exist, rounded to the nearest
              integer (a half is rounded up, to the lower grade; ICE's text does not say how a half is rounded), expected or
              provisional ratings left out (ICE Bond Index Methodologies, 30 April 2025, 'Composite rating algorithm', p.44, Table 4)
  amt         FISD amount outstanding in thousands (fisd_amt_out_hist, the latest action on or before the date; FISD offering_amt
              where no action precedes the date)
  in_default  S&P 'D' (22) or Moody's 'C' (21), the default definition of OSBAP's return code (stage2/steps/step1_returns.py
              lines 168 to 171)
Lock-out date: 'the third business day before the last business day of the month' (ICE, 'Rebalancing'); business days are
weekdays other than the Global Holidays New Year's Day, Good Friday and Christmas Day (ICE, 'Index Calculations on weekends and
holidays'). Each agency's series is a step function from its rating actions (merge_asof backward on the action date), a withdrawal
ends the series (as build_fisd_chars.py). The action date is FISD's rating_date: when an action became public is not recorded.
Population: formation-month keys of the source panel, before characteristic or future-return filters.
Out: data/ice_universe_inputs.parquet (cusip, fdate = formation month end, lockout, and the eight columns above with suffixes _me, _lo).
Run: python3 reference_pipeline/build_ice_universe_inputs.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from dateutil.easter import easter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
from build_fisd_chars import MDY_MAP, SP_MAP, WITHDRAWN, _step_to_monthly  # noqa: E402

OUT = ROOT / "data" / "ice_universe_inputs.parquet"
FITCH_MAP = {**SP_MAP, "DD": SP_MAP["D"], "DDD": SP_MAP["D"]}           # ICE Table 4: Fitch uses S&P's letters, D = 22
FITCH_WITHDRAWN = {"NR", "WD"}


def global_holidays(years) -> set:
    out = set()
    for y in years:
        out |= {pd.Timestamp(y, 1, 1), pd.Timestamp(easter(y)) - pd.Timedelta(days=2), pd.Timestamp(y, 12, 25)}
    return out


def lockout_date(month_end: pd.Timestamp, hol: set) -> pd.Timestamp:
    """The third Global Business Day before the last Global Business Day of the month of month_end."""
    is_bd = lambda d: d.weekday() < 5 and d not in hol
    d = month_end.normalize()
    while not is_bd(d):
        d -= pd.Timedelta(days=1)
    for _ in range(3):
        d -= pd.Timedelta(days=1)
        while not is_bd(d):
            d -= pd.Timedelta(days=1)
    return d


def round_half_up(x: pd.Series) -> pd.Series:
    return np.floor(x + 0.5)


def formation_keys(panel: pd.DataFrame, first_return="2003-08", last_return="2020-09") -> pd.DataFrame:
    """Use the observed formation-month roster without requiring its next row."""
    p = panel[["cusip", "date"]].copy()
    p["cusip"] = p["cusip"].astype("string").str.strip().str.upper()
    p["fdate"] = pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)
    first = (pd.Period(first_return, freq="M") - 1).to_timestamp("M")
    last = (pd.Period(last_return, freq="M") - 1).to_timestamp("M")
    if first > last:
        raise ValueError("First return month must not follow the last return month")
    p = p[p["fdate"].between(first, last) & p["cusip"].notna() & p["cusip"].ne("")]
    return p[["cusip", "fdate"]].drop_duplicates().sort_values(["fdate", "cusip"]).reset_index(drop=True)


def main(first_return="2003-08", last_return="2020-09") -> None:
    p = pq.read_table(ROOT / "data/main_panel_2025.parquet", columns=["cusip", "date"]).to_pandas()
    g = formation_keys(p, first_return, last_return)
    if g.empty:
        raise ValueError("No formation-month panel keys in the requested return window")
    hol = global_holidays(range(g["fdate"].dt.year.min(), g["fdate"].dt.year.max() + 1))
    lo = {m: lockout_date(m, hol) for m in g["fdate"].unique()}
    g["lockout"] = g["fdate"].map(lo)
    iss = pq.read_table(ROOT / "data/FISD_Mergent/fisd_mergedissue.parquet", columns=["complete_cusip", "issue_id", "offering_amt"]).to_pandas()
    iss["cusip"] = iss["complete_cusip"].astype("string").str.strip().str.upper()
    g = g.merge(iss.dropna(subset=["cusip"]).drop_duplicates("cusip")[["cusip", "issue_id", "offering_amt"]], on="cusip", how="left")
    ok = g["issue_id"].notna()
    r = pq.read_table(ROOT / "data/FISD_Mergent/fisd_ratings.parquet", columns=["issue_id", "rating", "rating_date", "rating_type"]).to_pandas()
    r["rating_date"] = pd.to_datetime(r["rating_date"], errors="coerce")
    r = r.dropna(subset=["issue_id", "rating_date"])
    r["issue_id"] = r["issue_id"].astype("int64")
    r["label"] = r["rating"].astype("string").str.strip()
    spec = {"sp": ("SPR", SP_MAP, WITHDRAWN["SPR"]), "mdy": ("MR", MDY_MAP, WITHDRAWN["MR"]), "fitch": ("FR", FITCH_MAP, FITCH_WITHDRAWN)}
    ev = {}
    for k, (typ, mp, wd) in spec.items():
        e = r[r["rating_type"] == typ].copy()
        e["num"] = e["label"].map(mp)
        ev[k] = e[e["num"].notna() | e["label"].isin(wd)]          # '(EXP)' expected ratings map to nothing and are left out
    a = pq.read_table(ROOT / "data/FISD_Mergent/fisd_amt_out_hist.parquet", columns=["issue_id", "effective_date", "amount_outstanding"]).to_pandas()
    a["rating_date"] = pd.to_datetime(a["effective_date"], errors="coerce")
    a = a.dropna(subset=["issue_id", "rating_date"])
    a["issue_id"] = a["issue_id"].astype("int64")
    for sfx, col in (("me", "fdate"), ("lo", "lockout")):
        grid = g.loc[ok, ["issue_id", col]].rename(columns={col: "date"}).copy()
        grid["issue_id"] = grid["issue_id"].astype("int64")
        vals = {k: pd.Series(np.nan, index=g.index) for k in spec}
        for k in spec:
            vals[k][ok] = _step_to_monthly(ev[k], grid, "num").values
        g[f"rating_spm_{sfx}"] = vals["sp"].fillna(vals["mdy"])
        g[f"comp_{sfx}"] = round_half_up(pd.concat(vals.values(), axis=1).mean(axis=1))
        g[f"comp_half_{sfx}"] = (pd.concat(vals.values(), axis=1).mean(axis=1) % 1 == 0.5)
        amt = pd.Series(np.nan, index=g.index)
        amt[ok] = _step_to_monthly(a, grid, "amount_outstanding").values
        g[f"amt_{sfx}"] = amt.fillna(g["offering_amt"])
        g[f"in_default_{sfx}"] = (vals["sp"] == 22) | (vals["mdy"] == 21)
    g = g.drop(columns=["issue_id", "offering_amt"])
    g.to_parquet(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(g):,} bond-months, {g['cusip'].nunique():,} bonds; formation months "
          f"{g['fdate'].min():%Y-%m} to {g['fdate'].max():%Y-%m}")
    for c in ("rating_spm_me", "comp_me", "comp_lo", "amt_me", "amt_lo"):
        print(f"  {c}: present {g[c].notna().mean():.2%}")
    print(f"  composite average exactly on a half: {g['comp_half_me'].sum():,} (month end), {g['comp_half_lo'].sum():,} (lock-out)")
    print(f"  in default: {g['in_default_me'].sum():,} (month end), {g['in_default_lo'].sum():,} (lock-out)")
    print("  lock-out dates, first three:", {str(k.date()): str(v.date()) for k, v in list(sorted(lo.items()))[:3]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-return", default="2003-08")
    parser.add_argument("--last-return", default="2020-09")
    args = parser.parse_args()
    main(args.first_return, args.last_return)
