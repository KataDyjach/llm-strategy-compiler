import pandas as pd
import numpy as np

SPR = ["AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-",
       "B+","B","B-","CCC+","CCC","CCC-","CC","C","D"]
MR = ["Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3","Ba1","Ba2","Ba3",
      "B1","B2","B3","Caa1","Caa2","Caa3","Ca","C","D"]
SPR_MAP = {g: i + 1 for i, g in enumerate(SPR)}
MR_MAP = {g: i + 1 for i, g in enumerate(MR)}


def main():
    panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
    panel["cusip"] = panel["cusip"].astype(object)
    panel = panel[panel["cusip"].notna()].copy()
    panel["cusip"] = panel["cusip"].astype(str)
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel["key"] = panel["cusip"].str.strip().str.upper()
    panel = panel.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

    iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
    iss = iss[iss["complete_cusip"].notna()].copy()
    iss["key"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
    iss = iss.drop_duplicates("key", keep="first")[["key", "issue_id"]]
    iss["issue_id"] = iss["issue_id"].astype("float64")

    panel = panel.merge(iss, on="key", how="left")

    rat = pd.read_parquet("/inputs/fisd_ratings.parquet",
                          columns=["issue_id", "rating", "rating_date", "rating_type"])
    rat["_row"] = np.arange(len(rat))
    rat = rat[rat["rating_type"].isin(["SPR", "MR"])]
    rat = rat[rat["issue_id"].isin(panel["issue_id"].dropna().unique())]
    rat["issue_id"] = rat["issue_id"].astype("float64")
    rat["rdate"] = pd.to_datetime(rat["rating_date"], errors="coerce").astype("datetime64[ns]")
    rat = rat[rat["rdate"].notna()]
    lab = rat["rating"].astype(object).where(rat["rating"].notna(), None)
    lab = lab.map(lambda x: x.strip() if isinstance(x, str) else None)
    rat["lab"] = lab

    base = panel[panel["issue_id"].notna()][["issue_id", "date"]].drop_duplicates()
    base = base.sort_values("date").reset_index(drop=True)

    res = {}
    for typ, mp, wd in (("SPR", SPR_MAP, {"NR"}), ("MR", MR_MAP, {"NR", "WR"})):
        r = rat[rat["rating_type"] == typ].copy()
        val = r["lab"].map(mp)
        is_wd = r["lab"].isin(wd)
        r["val"] = val.astype("float64")
        keep = val.notna() | is_wd
        r = r[keep]
        r = r.sort_values(["rdate", "_row"], kind="mergesort")
        r = r.drop_duplicates(["issue_id", "rdate"], keep="last")
        r = r[["issue_id", "rdate", "val"]].sort_values("rdate").reset_index(drop=True)
        m = pd.merge_asof(base, r, left_on="date", right_on="rdate", by="issue_id",
                          direction="backward")
        res[typ] = m.set_index(["issue_id", "date"])["val"]

    idx = pd.MultiIndex.from_frame(panel[["issue_id", "date"]])
    sp = res["SPR"].reindex(idx).to_numpy()
    mo = res["MR"].reindex(idx).to_numpy()
    value = np.where(np.isnan(sp), mo, sp).astype("float64")
    value[panel["issue_id"].isna().to_numpy()] = np.nan

    out = pd.DataFrame({"cusip": panel["cusip"].astype(str),
                        "date": panel["date"].astype("datetime64[ns]"),
                        "value": value})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
