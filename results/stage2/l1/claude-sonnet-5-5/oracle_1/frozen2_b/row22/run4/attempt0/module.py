import numpy as np
import pandas as pd

SP = ["AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-",
      "B+","B","B-","CCC+","CCC","CCC-","CC","C","D"]
MD = ["Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3","Ba1","Ba2","Ba3",
      "B1","B2","B3","Caa1","Caa2","Caa3","Ca","C","D"]
SPMAP = {k: float(i + 1) for i, k in enumerate(SP)}
MDMAP = {k: float(i + 1) for i, k in enumerate(MD)}


def agency_series(rt, rtype, gradeMap, withdraw, panel_keys):
    r = rt[rt["rating_type"] == rtype].copy()
    lab = r["rating"]
    code = lab.map(gradeMap)
    is_w = lab.isin(withdraw)
    elig = code.notna() | is_w
    r = r.loc[elig.values].copy()
    r["code"] = code[elig].values  # NaN for withdrawals
    # stable sort by date keeps file order within ties; keep last per issue/date
    r = r.sort_values(["rating_date", "issue_id"], kind="mergesort")
    r = r.drop_duplicates(["issue_id", "rating_date"], keep="last")
    r = r[["issue_id", "rating_date", "code"]].sort_values("rating_date", kind="mergesort")
    left = panel_keys.sort_values("date", kind="mergesort")
    m = pd.merge_asof(left, r, left_on="date", right_on="rating_date",
                      by="issue_id", direction="backward")
    return m[["cusip", "date", "code"]]


def main():
    panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
    panel["cusip"] = panel["cusip"].astype(object)
    panel = panel[panel["cusip"].notna()].copy()
    panel["cusip"] = panel["cusip"].astype(str)
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel["ckey"] = panel["cusip"].str.strip().str.upper()
    panel = panel.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

    iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
    iss["ckey"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
    iss = iss.drop_duplicates("ckey", keep="first")[["ckey", "issue_id"]]
    iss["issue_id"] = iss["issue_id"].astype("float64")

    panel = panel.merge(iss, on="ckey", how="left")
    keys = panel[panel["issue_id"].notna()][["cusip", "date", "issue_id"]].copy()

    rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
    rt["rating_type"] = rt["rating_type"].astype(str).str.strip()
    rt = rt[rt["rating_type"].isin(["SPR", "MR"]) & rt["issue_id"].isin(keys["issue_id"].unique())].copy()
    rt["issue_id"] = rt["issue_id"].astype("float64")
    rt["rating"] = rt["rating"].astype(object).where(rt["rating"].notna(), "").astype(str).str.strip()
    rt["rating_date"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
    rt = rt[rt["rating_date"].notna()].reset_index(drop=True)

    sp = agency_series(rt, "SPR", SPMAP, {"NR"}, keys).rename(columns={"code": "sp"})
    md = agency_series(rt, "MR", MDMAP, {"NR", "WR"}, keys).rename(columns={"code": "md"})

    out = panel[["cusip", "date"]].merge(sp, on=["cusip", "date"], how="left") \
                                  .merge(md, on=["cusip", "date"], how="left")
    out["value"] = out["sp"].where(out["sp"].notna(), out["md"]).astype("float64")
    out = out[["cusip", "date", "value"]]
    out["date"] = out["date"].astype("datetime64[ns]")

    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
