"""
FISD-derived characteristics: Coupon and Rating.

KPP Appendix A, verbatim:
  "Coupon, face value, and [age] are attributes of the bond issue."
  "Rating is a number from 1 to 22, where 1 is S&P AAA and 22 is already in
   default."

COUPON is a static attribute of the issue, so it is simply carried onto every
bond-month of that issue.

RATING is an event series, not a monthly series. FISD records one row per
rating action with a rating_date. The monthly column is therefore built as a
STEP FUNCTION: the most recent rating action on or before the end of month t is
the value for month t, held until the next action. No interpolation, and no
look-ahead, because rating_date is the announcement date.

Agency: rating_type SPR is Standard and Poor's, which is the scale KPP name.
The 22 S&P long-term grades map 1 to 22 in order, AAA to D; the 22 Moody's
grades (MR) map onto the same numbers, Aaa to D. RATING is the S&P issue rating
where a bond-month has one, else the Moody's issue rating: OSBAP's own rule
(its stage 1 keeps a bond with "an S&P or a Moody's rating"). Both agencies'
series are also kept as rating_sp and rating_mdy. Measured before the build
(tools/checks_2026_09_29.py [C]): 28,283 window bond-months (2.24%) have no
S&P grade and all of them have a Moody's grade.

WITHDRAWN RATINGS. An S&P action labelled NR (not rated) and a Moody's action
labelled WR (withdrawn) are not grades. NR_ENDS_RATING = True: the withdrawal
ends that agency's series, so the
bond falls to the other agency's grade (3,147 of the 3,262 window bond-months
that carried an S&P grade after an NR, checks [C]) or has none and leaves the
sample (115). False would ignore the action and carry the previous grade on.

Run:  python3 reference_pipeline/build_fisd_chars.py
Out:  data/fisd_chars.parquet   (cusip, date, coupon, rating, rating_sp, rating_mdy)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

DATA = Path("data")
FISD = DATA / "FISD_Mergent"
OUT = DATA / "fisd_chars.parquet"

# S&P long-term issue credit rating scale, 22 grades, KPP's ordering.
SP_SCALE = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
            "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC",
            "C", "D"]
SP_MAP = {g: i + 1 for i, g in enumerate(SP_SCALE)}
# Moody's grades on the same 22 numbers: the fallback where a bond has no S&P grade.
MDY_SCALE = ["Aaa", "Aa1", "Aa2", "Aa3", "A1", "A2", "A3", "Baa1", "Baa2",
             "Baa3", "Ba1", "Ba2", "Ba3", "B1", "B2", "B3", "Caa1", "Caa2",
             "Caa3", "Ca", "C", "D"]
MDY_MAP = {g: i + 1 for i, g in enumerate(MDY_SCALE)}
NR_ENDS_RATING = True    # a withdrawal (FISD's NR at either agency) ends that agency's series instead of carrying the grade forward
WITHDRAWN = {"SPR": {"NR"}, "MR": {"NR", "WR"}}   # FISD labels a Moody's withdrawal NR as well (no WR occurs)


def _step_to_monthly(ev: pd.DataFrame, grid: pd.DataFrame, col: str) -> pd.Series:
    """
    Carry an event series onto a monthly grid as a step function.

    merge_asof with direction="backward" takes, for each bond-month, the most
    recent event at or before that month end. That is the definition of a step
    function and it cannot see a future action.
    """
    ev = ev.sort_values("rating_date", kind="mergesort")   # stable: same-day actions keep the file order
    g = grid.sort_values("date")
    out = pd.merge_asof(g, ev[["issue_id", "rating_date", col]].rename(
        columns={"rating_date": "date"}), on="date", by="issue_id",
        direction="backward")
    # See the note in build_accounting_chars._step: merge_asof returns rows in
    # date order, so this MUST be reindexed to the caller's order before the
    # caller assigns it positionally.
    return out.set_index(g.index)[col].reindex(grid.index)


def main() -> None:
    panel = pq.read_table(DATA / "main_panel_2025.parquet",
                          columns=["cusip", "date"]).to_pandas()
    panel["date"] = pd.to_datetime(panel["date"])
    panel["cusip"] = panel["cusip"].astype("string").str.strip().str.upper()
    n0 = len(panel)
    print(f"bond-months                {n0:,}")

    # ---- issue attributes: coupon, and the bond -> issue_id key -------------
    iss = pq.read_table(FISD / "fisd_mergedissue.parquet",
                        columns=["complete_cusip", "issue_id", "coupon",
                                 "coupon_type", "interest_frequency"]).to_pandas()
    iss["cusip"] = iss["complete_cusip"].astype("string").str.strip().str.upper()
    iss = iss.dropna(subset=["cusip"]).drop_duplicates("cusip")
    panel = panel.merge(iss[["cusip", "issue_id", "coupon", "coupon_type",
                             "interest_frequency"]], on="cusip", how="left")
    print(f"  matched to a FISD issue  {100*panel.issue_id.notna().mean():6.2f}%")
    print(f"  coupon present           {100*panel.coupon.notna().mean():6.2f}%")

    # ---- rating events ------------------------------------------------------
    r = pq.read_table(FISD / "fisd_ratings.parquet",
                      columns=["issue_id", "rating", "rating_date",
                               "rating_type"]).to_pandas()
    r["rating_date"] = pd.to_datetime(r["rating_date"], errors="coerce")
    r = r.dropna(subset=["issue_id", "rating_date"])
    r["issue_id"] = r["issue_id"].astype("int64")

    r["label"] = r["rating"].astype("string").str.strip()
    sp = r[r["rating_type"] == "SPR"].copy()
    sp["rating_num"] = sp["label"].map(SP_MAP)
    md = r[r["rating_type"] == "MR"].copy()
    md["rating_mdy"] = md["label"].map(MDY_MAP)
    n_nr = int(sp["label"].isin(WITHDRAWN["SPR"]).sum())
    n_wr = int(md["label"].isin(WITHDRAWN["MR"]).sum())
    if NR_ENDS_RATING:
        # keep the withdrawal as an event with no grade: merge_asof then carries
        # the missing value forward until the next grade, ending the series
        sp = sp[sp["rating_num"].notna() | sp["label"].isin(WITHDRAWN["SPR"])]
        md = md[md["rating_mdy"].notna() | md["label"].isin(WITHDRAWN["MR"])]
    else:
        sp = sp.dropna(subset=["rating_num"])
        md = md.dropna(subset=["rating_mdy"])
    print(f"  S&P actions on scale     {len(sp):,} over {sp.issue_id.nunique():,} issues"
          f"  (NR actions {n_nr:,}, {'end the series' if NR_ENDS_RATING else 'ignored'})")
    print(f"  Moody's actions on scale {len(md):,} over {md.issue_id.nunique():,} issues"
          f"  (NR or WR actions {n_wr:,}, {'end the series' if NR_ENDS_RATING else 'ignored'})")

    grid = panel[["issue_id", "date"]].copy()
    grid["issue_id"] = pd.to_numeric(grid["issue_id"], errors="coerce")
    ok = grid["issue_id"].notna()
    grid.loc[ok, "issue_id"] = grid.loc[ok, "issue_id"].astype("int64")

    panel["rating_sp"] = np.nan
    panel["rating_mdy"] = np.nan
    sub = grid[ok].copy()
    sub["issue_id"] = sub["issue_id"].astype("int64")
    panel.loc[ok, "rating_sp"] = _step_to_monthly(sp, sub, "rating_num").values
    panel.loc[ok, "rating_mdy"] = _step_to_monthly(md, sub, "rating_mdy").values
    # row 22: S&P where present, else Moody's, on the one scale
    panel["rating"] = panel["rating_sp"].fillna(panel["rating_mdy"])

    print(f"  rating (S&P) present     {100*panel.rating_sp.notna().mean():6.2f}%")
    print(f"  rating (Moody's) present {100*panel.rating_mdy.notna().mean():6.2f}%")
    either = panel["rating_sp"].notna() | panel["rating_mdy"].notna()
    print(f"  either agency            {100*either.mean():6.2f}%")
    n_fb = int((panel["rating_sp"].isna() & panel["rating_mdy"].notna()).sum())
    print(f"  rating (S&P else Moody's) present {100*panel.rating.notna().mean():6.2f}%  "
          f"(Moody's fills {n_fb:,} bond-months)")
    assert panel["rating"].notna().sum() == either.sum(), "fallback must fill exactly the S&P gaps"

    assert len(panel) == n0, "row count changed"
    assert panel.duplicated(["cusip", "date"]).sum() == 0, "duplicate bond-months"

    out = panel[["cusip", "date", "coupon", "rating", "rating_sp", "rating_mdy",
                 "coupon_type", "interest_frequency"]]
    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"\nwrote {OUT}  rows {len(out):,}")

    print("\nrating distribution, S&P else Moody's (1 = AAA, 22 = D):")
    vc = panel["rating"].value_counts().sort_index()
    for k, v in vc.items():
        print(f"  {int(k):>2}  {SP_SCALE[int(k)-1]:<5}{v:>10,}  {100*v/either.sum():5.2f}%")


if __name__ == "__main__":
    main()
