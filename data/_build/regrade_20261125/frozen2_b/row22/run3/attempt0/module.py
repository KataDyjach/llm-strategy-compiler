import pandas as pd, numpy as np, os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
iss = iss.drop_duplicates("cusip", keep="first")[["cusip", "issue_id"]]

panel = panel.merge(iss, on="cusip", how="left")

rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
rt["row"] = np.arange(len(rt))
rt = rt[rt["rating_type"].isin(["SPR", "MR"]) & rt["issue_id"].isin(panel["issue_id"].dropna().unique())].copy()
rt["rating"] = rt["rating"].astype(str).str.strip()
rt["rdate"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
rt = rt[rt["rdate"].notna()]

sp = ["AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-","B+","B","B-",
      "CCC+","CCC","CCC-","CC","C","D"]
mo = ["Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3","Ba1","Ba2","Ba3","B1","B2","B3",
      "Caa1","Caa2","Caa3","Ca","C","D"]
maps = {"SPR": {g: i + 1 for i, g in enumerate(sp)}, "MR": {g: i + 1 for i, g in enumerate(mo)}}
maps["SPR"]["NR"] = np.nan
maps["MR"]["NR"] = np.nan
maps["MR"]["WR"] = np.nan

pk = panel[panel["issue_id"].notna()][["cusip", "date", "issue_id"]].sort_values("date").reset_index(drop=True)
res = {}
for typ in ["SPR", "MR"]:
    r = rt[rt["rating_type"] == typ].copy()
    m = maps[typ]
    r = r[r["rating"].isin(m.keys())]
    r["code"] = r["rating"].map(m).astype(float)
    r = r.sort_values(["rdate", "row"]).drop_duplicates(["issue_id", "rdate"], keep="last")
    r = r[["issue_id", "rdate", "code"]].sort_values("rdate")
    out = pd.merge_asof(pk, r, left_on="date", right_on="rdate", by="issue_id",
                        direction="backward", allow_exact_matches=True)
    res[typ] = out["code"].values
pk["value"] = np.where(np.isnan(res["SPR"]), res["MR"], res["SPR"]).astype("float64")

out = panel[["cusip", "date"]].merge(pk[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
