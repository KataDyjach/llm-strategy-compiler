import pandas as pd
import numpy as np

SP = ["AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-",
      "B+","B","B-","CCC+","CCC","CCC-","CC","C","D"]
MD = ["Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3","Ba1","Ba2","Ba3",
      "B1","B2","B3","Caa1","Caa2","Caa3","Ca","C","D"]
SPMAP = {k: float(i + 1) for i, k in enumerate(SP)}
MDMAP = {k: float(i + 1) for i, k in enumerate(MD)}

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
iss = iss.drop_duplicates("cusip", keep="first")[["cusip", "issue_id"]]

panel = panel.merge(iss, on="cusip", how="left")

rat = pd.read_parquet("/inputs/fisd_ratings.parquet")
rat["row"] = np.arange(len(rat))
rat = rat[rat["rating_type"].isin(["SPR", "MR"])].copy()
rat["rating"] = rat["rating"].astype(str).str.strip()
rat["rd"] = pd.to_datetime(rat["rating_date"], errors="coerce").astype("datetime64[ns]")
rat = rat[rat["rd"].notna() & rat["issue_id"].notna()]
rat = rat[rat["issue_id"].isin(panel["issue_id"].dropna().unique())]

def agency_values(rtype, mapping, withdraw):
    r = rat[rat["rating_type"] == rtype].copy()
    lab = r["rating"]
    val = lab.map(mapping)
    wd = lab.str.upper().isin(withdraw)
    r["val"] = val
    r = r[val.notna() | wd]
    r = r.sort_values(["rd", "row"], kind="mergesort")
    r = r[["issue_id", "rd", "val"]]
    left = panel.loc[panel["issue_id"].notna(), ["issue_id", "date"]].drop_duplicates()
    left = left.sort_values("date", kind="mergesort")
    m = pd.merge_asof(left, r, left_on="date", right_on="rd", by="issue_id",
                      direction="backward", allow_exact_matches=True)
    return m[["issue_id", "date", "val"]]

sp = agency_values("SPR", SPMAP, {"NR"}).rename(columns={"val": "sp"})
md = agency_values("MR", MDMAP, {"NR", "WR"}).rename(columns={"val": "md"})

out = panel.merge(sp, on=["issue_id", "date"], how="left").merge(md, on=["issue_id", "date"], how="left")
out["value"] = out["sp"].where(out["sp"].notna(), out["md"]).astype("float64")
out = out[["cusip", "date", "value"]]
out["cusip"] = out["cusip"].astype(str)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
