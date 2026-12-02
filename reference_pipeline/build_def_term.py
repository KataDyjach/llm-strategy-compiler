"""
DEF and TERM, the two bond legs of KPP's VIX-beta regression.

KPP Appendix A, verbatim: "VIX beta is the sum of coefficients on current and
lagged VIX in a regression of bond returns on Mkt-RF, HML, SMB, DEF, TERM, VIX,
and lagged VIX, run over the past 60 months."

KPP never define DEF or TERM. The names are Fama and French's (1993), who
introduce exactly two bond factors under those names. Their definitions, which
are what every subsequent paper means by the labels:

  TERM = the return on a long-term government bond minus the one-month
         Treasury bill rate, measured at the start of the month.
  DEF  = the return on a market portfolio of long-term corporate bonds minus
         the long-term government bond return.

Implementation here, and the choices inside it:

  TERM  CRSP Fixed Term Index, 20-Year Nominal (KYTREASNOX 2000008), monthly
        TMRETADJ, minus RF from the Fama-French factor file. Fama and French
        take the long-term government bond return from Ibbotson Associates,
        whose long-term government series is the 20-year bond; KPP say only
        "long-term". No other maturity is built.

  DEF   Our own corporate leg, because no ready-made long-term investment-grade
        corporate index return is on disk. Built from the bond panel as the
        value-weighted total return of investment-grade bonds with more than
        ten years to maturity, weighted by face value at the end of the previous
        month (the panel's first month: its own). Investment grade is
        taken from the FISD S&P rating built by build_fisd_chars.py, grade 10
        (BBB-) or better, which is the actual 22-notch scale rather than
        OSBAP's collapsed flag. Minus the same 20-year government return.

Run:  python3 reference_pipeline/build_def_term.py
Out:  data/def_term.parquet   (date, term, def_, govt20, corp_ig_long, rf, n_bonds)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

DATA = Path("data")
FISD = DATA / "FISD_Mergent"
OUT = DATA / "def_term.parquet"
GOVT_20Y = 2000008          # CRSP Fixed Term Index - 20-Year (Nominal)
MIN_MATURITY = 10.0         # years, "long-term" corporate
IG_MAX_GRADE = 10           # BBB- on the 1-22 S&P scale


def _ff_rf() -> pd.Series:
    """Monthly risk-free rate from the Fama-French factor file, as a decimal."""
    raw = pd.read_csv(DATA / "F-F_Research_Data_Factors 2.csv",
                      skiprows=3, names=["ym", "mktrf", "smb", "hml", "rf"])
    raw = raw[raw["ym"].astype(str).str.fullmatch(r"\s*\d{6}\s*")].copy()
    raw["date"] = pd.to_datetime(raw["ym"].astype(str).str.strip(),
                                 format="%Y%m") + pd.offsets.MonthEnd(0)
    for c in ("mktrf", "smb", "hml", "rf"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce") / 100.0
    return raw.set_index("date")[["mktrf", "smb", "hml", "rf"]]


def _rating_at(cusips: pd.Series, asof: pd.Timestamp) -> pd.Series:
    """The rating of each bond at the month end `asof`, by build_fisd_chars.py's rule (S&P, else
    Moody's, on one 22-grade scale; a withdrawal ends an agency's series), computed from the FISD
    rating actions directly. Used for the month before the panel starts, where fisd_chars.parquet
    has no row. Returned on the index of `cusips` (keyed, never positional)."""
    from build_fisd_chars import MDY_MAP, NR_ENDS_RATING, SP_MAP, WITHDRAWN, _step_to_monthly
    iss = pq.read_table(FISD / "fisd_mergedissue.parquet", columns=["complete_cusip", "issue_id"]).to_pandas()
    iss["cusip"] = iss["complete_cusip"].astype("string").str.strip().str.upper()
    iss = iss.dropna(subset=["cusip"]).drop_duplicates("cusip").set_index("cusip")["issue_id"]
    r = pq.read_table(FISD / "fisd_ratings.parquet", columns=["issue_id", "rating", "rating_date", "rating_type"]).to_pandas()
    r["rating_date"] = pd.to_datetime(r["rating_date"], errors="coerce")
    r = r.dropna(subset=["issue_id", "rating_date"])
    r["issue_id"] = r["issue_id"].astype("int64")
    r["label"] = r["rating"].astype("string").str.strip()
    sp = r[r["rating_type"] == "SPR"].copy()
    sp["rating_num"] = sp["label"].map(SP_MAP)
    md = r[r["rating_type"] == "MR"].copy()
    md["rating_mdy"] = md["label"].map(MDY_MAP)
    if NR_ENDS_RATING:
        sp = sp[sp["rating_num"].notna() | sp["label"].isin(WITHDRAWN["SPR"])]
        md = md[md["rating_mdy"].notna() | md["label"].isin(WITHDRAWN["MR"])]
    else:
        sp = sp.dropna(subset=["rating_num"])
        md = md.dropna(subset=["rating_mdy"])
    grid = pd.DataFrame({"issue_id": pd.to_numeric(cusips.map(iss), errors="coerce"), "date": asof},
                        index=cusips.index)
    sub = grid[grid["issue_id"].notna()].copy()
    sub["issue_id"] = sub["issue_id"].astype("int64")
    rs = _step_to_monthly(sp, sub, "rating_num")
    rm = _step_to_monthly(md, sub, "rating_mdy")
    return rs.fillna(rm).reindex(cusips.index)


def main() -> None:
    ff = _ff_rf()
    print(f"Fama-French factors  {ff.index.min():%Y-%m} to {ff.index.max():%Y-%m}  "
          f"{len(ff):,} months")

    t = pd.read_csv(DATA / "CRSP TREASURIES - Fixed Term Indexes.csv",
                    usecols=["KYTREASNOX", "MCALDT", "TMRETADJ", "TMYEARSTM"])
    t["date"] = pd.to_datetime(t["MCALDT"], errors="coerce") + pd.offsets.MonthEnd(0)
    # UNITS. TMRETADJ is published in PER CENT, not as a decimal: the 20-year
    # index averages 0.523 per cent a month with a standard deviation of 3.03,
    # and its TMYTM averages 4.66. ret_vw in the bond panel is a decimal. The
    # two legs of DEF must be on the same scale, so convert here once.
    t["TMRETADJ"] = t["TMRETADJ"] / 100.0
    g20 = (t[t["KYTREASNOX"] == GOVT_20Y].dropna(subset=["date"])
             .set_index("date")["TMRETADJ"].rename("govt20"))
    print(f"CRSP 20-year govt    {g20.index.min():%Y-%m} to {g20.index.max():%Y-%m}  "
          f"{len(g20):,} months")

    # ---- corporate leg, built from the panel --------------------------------
    p = pq.read_table(DATA / "main_panel_2025.parquet",
                      columns=["cusip", "date", "ret_vw", "fce_val", "tmat",
                               "country"]).to_pandas()
    p["date"] = pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)
    p["cusip"] = p["cusip"].astype("string").str.strip().str.upper()
    # Every country of domicile is in the
    # primary universe (the panel is US-dollar bonds reported to TRACE; the
    # non-US issuers are 11.8% of the window bond-months). The US-only universe
    # is a comparison run selected in pipeline.py (--universe us_only), not here.

    fc = pq.read_table(DATA / "fisd_chars.parquet",
                       columns=["cusip", "date", "rating"]).to_pandas()
    fc["date"] = pd.to_datetime(fc["date"]) + pd.offsets.MonthEnd(0)
    fc["cusip"] = fc["cusip"].astype("string").str.strip().str.upper()
    # The investment-grade portfolio of month t is formed on the rating known at the END
    # of month t-1 (a keyed one-month shift), not on the rating at the end of the return month.
    fc0 = fc.copy()
    fc["date"] = fc["date"] + pd.offsets.MonthEnd(1)
    p = p.merge(fc, on=["cusip", "date"], how="left")
    # The panel's first month has no previous month in fisd_chars: its rating at the end of the month
    # before the panel comes from the FISD rating actions by the same rule, so DEF starts with the panel.
    first = p["date"].min()
    m0 = p["date"].eq(first)
    p.loc[m0, "rating"] = _rating_at(p.loc[m0, "cusip"], first - pd.offsets.MonthEnd(1))
    # check: the same function at the end of the first month must reproduce fisd_chars for that month
    chk = fc0[fc0["date"].eq(first)].drop_duplicates("cusip").set_index("cusip")["rating"]
    re = _rating_at(pd.Series(chk.index, index=chk.index), first)
    both = chk.notna() | re.notna()
    agree = ((chk == re) | (chk.isna() & re.isna()))[both]
    print(f"first month {first:%Y-%m}: rating at {first - pd.offsets.MonthEnd(1):%Y-%m-%d} for "
          f"{int(p.loc[m0, 'rating'].notna().sum()):,} of {int(m0.sum()):,} bond-months; "
          f"check against fisd_chars at {first:%Y-%m}: {int(agree.sum()):,} of {int(both.sum()):,} agree")
    assert agree.all(), "the first-month rating function does not reproduce build_fisd_chars"

    # The weights are the face values at the END of month t-1, when the portfolio is formed (a keyed
    # one-month shift, like the rating). The panel's first month has no earlier row, so it keeps its own
    # face value; every later leg bond-month has a t-1 row (tools/measure_def_faceval_2026_10_05.py).
    prev = p[["cusip", "date", "fce_val"]].rename(columns={"fce_val": "w_face"})
    prev["date"] = prev["date"] + pd.offsets.MonthEnd(1)
    n_p = len(p)
    p = p.merge(prev, on=["cusip", "date"], how="left")
    assert len(p) == n_p, "duplicate (cusip, month) rows in the panel"
    m0 = p["date"].eq(first)
    p.loc[m0, "w_face"] = p.loc[m0, "fce_val"]
    sel = (p["rating"].notna() & (p["rating"] <= IG_MAX_GRADE)
           & (p["tmat"] >= MIN_MATURITY)
           & p["ret_vw"].notna() & p["w_face"].notna() & (p["w_face"] > 0))
    c = p[sel].copy()
    print(f"corporate leg        {len(c):,} bond-months, "
          f"{c.cusip.nunique():,} bonds, IG and maturity >= {MIN_MATURITY:.0f}y")

    corp = (c.groupby("date")
              .apply(lambda d: np.average(d["ret_vw"], weights=d["w_face"]),
                     include_groups=False)
              .rename("corp_ig_long"))
    nb = c.groupby("date").size().rename("n_bonds")

    df = pd.concat([corp, nb, g20, ff["rf"]], axis=1).dropna(subset=["corp_ig_long"])
    df["term"] = df["govt20"] - df["rf"]
    df["def_"] = df["corp_ig_long"] - df["govt20"]
    df = df.dropna(subset=["term", "def_"])
    df.index.name = "date"

    print(f"\nDEF and TERM         {df.index.min():%Y-%m} to {df.index.max():%Y-%m}  "
          f"{len(df):,} months")
    print("\nmonthly summary, per cent:")
    s = (100 * df[["term", "def_", "govt20", "corp_ig_long", "rf"]]).describe().T
    print(s[["mean", "std", "min", "max"]].round(3).to_string())
    print(f"\ncorrelation of DEF with TERM: {df['term'].corr(df['def_']):.3f}")
    print(f"bonds in the corporate leg: median {df['n_bonds'].median():.0f}, "
          f"min {df['n_bonds'].min():.0f}, max {df['n_bonds'].max():.0f}")

    df.reset_index().to_parquet(OUT, index=False, compression="zstd")
    print(f"\nwrote {OUT}  rows {len(df):,}")


if __name__ == "__main__":
    main()
