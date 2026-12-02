import pandas as pd
import numpy as np
import os

SP = ["AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-",
      "B+","B","B-","CCC+","CCC","CCC-","CC","C","D"]
MO = ["Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3","Ba1","Ba2","Ba3",
      "B1","B2","B3","Caa1","Caa2","Caa3","Ca","C","D"]
SPMAP = {k: float(i + 1) for i, k in enumerate(SP)}
MOMAP = {k: float(i + 1) for i, k in enumerate(MO)}

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
iss = iss.drop_duplicates("cusip", keep="first")[["cusip", "issue_id"]]

panel = panel.merge(iss, on="cusip", how="left")

rat = pd.read_parquet("/inputs/fisd_ratings.parquet",
                      columns=["issue_id", "rating", "rating_date", "rating_type"])
rat["row"] = np.arange(len(rat))
rat["rating_type"] = rat["rating_type"].astype(str).str.strip()
rat = rat[rat["rating_type"].isin(["SPR", "MR"])].copy()
rat["rating"] = rat["rating"].astype(str).str.strip()
rat["rd"] = pd.to_datetime(rat["rating_date"], errors="coerce").astype("datetime64[ns]")
rat = rat[rat["rd"].notna() & rat["issue_id"].notna()]
rat = rat[rat["issue_id"].isin(panel["issue_id"].dropna().unique())]

valid_ids = panel.loc[panel["issue_id"].notna(), ["issue_id", "date"]].drop_duplicates()
valid_ids = valid_ids.sort_values("date").reset_index(drop=True)


def agency(rtype, mp, withdraw):
    r = rat[rat["rating_type"] == rtype].copy()
    code = r["rating"].map(mp)
    wd = r["rating"].isin(withdraw)
    r["code"] = code
    r = r[code.notna() | wd]
    r = r.sort_values(["rd", "row"])
    r = r.drop_duplicates(["issue_id", "rd"], keep="last")
    r = r.sort_values("rd")[["issue_id", "rd", "code"]]
    r["flag"] = 1.0
    out = pd.merge_asof(valid_ids, r, left_on="date", right_on="rd", by="issue_id",
                        direction="backward")
    return out[["issue_id", "date", "code"]]


sp = agency("SPR", SPMAP, {"NR"}).rename(columns={"code": "sp"})
mo = agency("MR", MOMAP, {"NR", "WR"}).rename(columns={"code": "mo"})

v = valid_ids.merge(sp, on=["issue_id", "date"], how="left").merge(mo, on=["issue_id", "date"], how="left")
v["value"] = v["sp"].where(v["sp"].notna(), v["mo"])

res = panel.merge(v[["issue_id", "date", "value"]], on=["issue_id", "date"], how="left")
res = res[["cusip", "date", "value"]].copy()
res["value"] = res["value"].astype("float64")
res["date"] = res["date"].astype("datetime64[ns]")

os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
