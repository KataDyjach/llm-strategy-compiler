import numpy as np
import pandas as pd

SP = ["AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-",
      "B+","B","B-","CCC+","CCC","CCC-","CC","C","D"]
MD = ["Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3","Ba1","Ba2","Ba3",
      "B1","B2","B3","Caa1","Caa2","Caa3","Ca","C","D"]
SPMAP = {k: float(i + 1) for i, k in enumerate(SP)}
MDMAP = {k: float(i + 1) for i, k in enumerate(MD)}


def norm(s):
    return s.astype(str).str.strip().str.upper()


def main():
    panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
    panel["cusip"] = panel["cusip"].astype(object)
    panel = panel[panel["cusip"].notna()].copy()
    panel["cusip"] = panel["cusip"].astype(str)
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel["key"] = norm(panel["cusip"])
    panel = panel.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

    iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
    iss = iss[iss["complete_cusip"].notna() & iss["issue_id"].notna()].copy()
    iss["key"] = norm(iss["complete_cusip"])
    iss = iss.drop_duplicates("key", keep="first")[["key", "issue_id"]]
    iss["issue_id"] = iss["issue_id"].astype("float64")

    panel = panel.merge(iss, on="key", how="left")

    rat = pd.read_parquet("/inputs/fisd_ratings.parquet")
    rat["row"] = np.arange(len(rat))
    rat = rat[rat["issue_id"].isin(panel["issue_id"].dropna().unique())]
    rat["rating_type"] = rat["rating_type"].astype(str).str.strip().str.upper()
    rat = rat[rat["rating_type"].isin(["SPR", "MR"])].copy()
    rat["rating"] = rat["rating"].astype(str).str.strip()
    rat["rdate"] = pd.to_datetime(rat["rating_date"], errors="coerce").astype("datetime64[ns]")
    rat = rat[rat["rdate"].notna()]

    panel["value"] = np.nan
    res = {}
    base = panel[panel["issue_id"].notna()][["cusip", "date", "issue_id"]].copy()
    base["ord"] = np.arange(len(base))
    base = base.sort_values("date", kind="mergesort")

    for typ, mp, wd in (("SPR", SPMAP, {"NR"}), ("MR", MDMAP, {"NR", "WR"})):
        r = rat[rat["rating_type"] == typ].copy()
        r["code"] = r["rating"].map(mp)
        withdraw = r["rating"].isin(wd)
        r = r[r["code"].notna() | withdraw]
        # value: code, NaN for withdrawal
        r = r.sort_values(["rdate", "row"], kind="mergesort")
        r = r.drop_duplicates(["issue_id", "rdate"], keep="last")
        r = r[["issue_id", "rdate", "code"]].sort_values("rdate", kind="mergesort")
        m = pd.merge_asof(base, r, left_on="date", right_on="rdate", by="issue_id",
                          direction="backward")
        res[typ] = m.sort_values("ord")["code"].to_numpy()

    base = base.sort_values("ord")
    val = np.where(~np.isnan(res["SPR"]), res["SPR"], res["MR"])
    base["value"] = val.astype("float64")
    out = panel[["cusip", "date"]].merge(base[["cusip", "date", "value"]],
                                          on=["cusip", "date"], how="left")
    out["value"] = out["value"].astype("float64")
    out["date"] = out["date"].astype("datetime64[ns]")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
