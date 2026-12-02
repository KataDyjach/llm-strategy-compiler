"""
Mom. 6m industry (row 13) and Mom. 6m x ratings (row 14).

Both are transformations of Mom. 6m applied within a single month, which is
why the specification records their window as inherited: neither reaches back
in time on its own.

  row 13  KPP: "mom. 6m industry is industry-adjusted 6-2 momentum of bond
          returns." That fixes the input and leaves "adjusted" undefined. The
          cited source, Jorion and Zhang (2009), adjusts equity event-study
          returns by a two-factor market model rather than demeaning, so it is
          not transferable. Construction: plain demeaning within the Fama-French
          17 industry of the issuer (as DNR), value-weighted by face value, with the
          bond's own firm included. Value-weighted and not leave-one-out are
          both corroborated by Novy-Marx (2013), who demeans within FF49 using
          value-weighted industry portfolios.
          Comparison column: the FF30 grouping (mom6_ind_ff30).

  row 14  KPP: "mom. 6m x ratings is bond return momentum times the numerical
          rating." Unambiguous, FROM_PAPER. The rating is the 22-notch number
          of row 22 built by build_fisd_chars.py (S&P, else Moody's). Mom. 6m is
          the SUMMED total return of row 12, so rows 13 and 14 follow it: calendar
          months; the versions over the bond's five previous observations are
          mom6_ind_rows and mom6_rat_rows (from mom6_m_rows, comparison run 'rows').

Run:  python3 reference_pipeline/build_momentum_derived.py
Out:  data/momentum_derived.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

DATA = Path("data")
OUT = DATA / "momentum_derived.parquet"


from build_industry_dated import dated_industry   # dated Fama-French industries

def _demean(df: pd.DataFrame, grp: str, val: str, wt: str | None) -> pd.Series:
    """Value-weighted (or equal-weighted) demeaning within grp, per month."""
    d = df.dropna(subset=[val, grp])
    if wt is None:
        mu = d.groupby(["date", grp])[val].transform("mean")
    else:
        d = d.dropna(subset=[wt])
        num = d.groupby(["date", grp]).apply(
            lambda x: np.average(x[val], weights=x[wt].clip(lower=0) + 1e-12),
            include_groups=False).rename("mu")
        mu = d.merge(num.reset_index(), on=["date", grp], how="left")["mu"].values
    out = pd.Series(np.nan, index=df.index)
    out.loc[d.index] = d[val].values - np.asarray(mu)
    return out


def main() -> None:
    p = pq.read_table(DATA / "main_panel_2025.parquet",
                      columns=["cusip", "date", "ff30num", "ff17num", "fce_val",
                               "country"]).to_pandas()
    p["date"] = pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)
    p["cusip"] = p["cusip"].astype("string").str.strip().str.upper()
    p = dated_industry(p)            # not OSBAP's undated FISD industry
    # Every country of domicile is in the
    # primary universe (the panel is US-dollar bonds reported to TRACE; the
    # non-US issuers are 11.8% of the window bond-months). The US-only universe
    # is a comparison run selected in pipeline.py (--universe us_only), not here.
    p = p.drop(columns=["country"])

    mw = pq.read_table(DATA / "monthly_window_chars.parquet",
                       columns=["cusip", "date", "mom6_m", "mom6_m_rows", "mom6_m_min3"]).to_pandas()
    mw["date"] = pd.to_datetime(mw["date"]) + pd.offsets.MonthEnd(0)
    mw["cusip"] = mw["cusip"].astype("string").str.strip().str.upper()
    p = p.merge(mw, on=["cusip", "date"], how="left")

    fc = pq.read_table(DATA / "fisd_chars.parquet",
                       columns=["cusip", "date", "rating"]).to_pandas()
    fc["date"] = pd.to_datetime(fc["date"]) + pd.offsets.MonthEnd(0)
    fc["cusip"] = fc["cusip"].astype("string").str.strip().str.upper()
    p = p.merge(fc, on=["cusip", "date"], how="left")
    print(f"rows {len(p):,}   mom6_m {100*p.mom6_m.notna().mean():5.2f}%   "
          f"rating {100*p.rating.notna().mean():5.2f}%   "
          f"ff30 {100*p.ff30num.notna().mean():5.2f}%")

    p = p.reset_index(drop=True)
    # The Fama-French 17 industries, as DNR's 'Portfolios are formed based on the
    # Fama-French Industry 17 classification'; KPP's 'industry-adjusted' construction (demeaning) is kept.
    p["mom6_ind"] = _demean(p, "ff17num", "mom6_m", "fce_val")       # PRIMARY
    p["mom6_ind_ff30"] = _demean(p, "ff30num", "mom6_m", "fce_val")  # comparison
    p["mom6_rat"] = p["mom6_m"] * p["rating"]
    # Comparison run: rows 13 and 14 built from
    # the 3-of-5 bond momentum, so the four momentum rows move together.
    # comparison run 'rows': the versions over the bond's five previous observations
    p["mom6_ind_rows"] = _demean(p, "ff17num", "mom6_m_rows", "fce_val")
    p["mom6_rat_rows"] = p["mom6_m_rows"] * p["rating"]
    p["mom6_ind_min3"] = _demean(p, "ff17num", "mom6_m_min3", "fce_val")
    p["mom6_rat_min3"] = p["mom6_m_min3"] * p["rating"]

    cols = ["cusip", "date", "mom6_ind", "mom6_ind_ff30", "mom6_rat",
            "mom6_ind_min3", "mom6_rat_min3", "mom6_ind_rows", "mom6_rat_rows"]
    out = p[cols]
    print("\ncoverage and levels:")
    print(out[cols[2:]].describe().T[["count", "mean", "25%", "50%", "75%"]]
          .round(5).to_string())
    print("\nsanity: the value-weighted industry mean of the demeaned column "
          "must be zero within each month and industry")
    chk = p.dropna(subset=["mom6_ind", "ff17num", "fce_val"])
    g = chk.groupby(["date", "ff17num"]).apply(
        lambda x: np.average(x["mom6_ind"], weights=x["fce_val"].clip(lower=0) + 1e-12),
        include_groups=False)
    print(f"  largest absolute group mean: {np.abs(g).max():.3e}")

    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"\nwrote {OUT}  rows {len(out):,}")


if __name__ == "__main__":
    main()
