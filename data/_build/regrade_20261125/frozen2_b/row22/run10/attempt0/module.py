import pandas as pd
import numpy as np
import os

SPR = ["AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-",
       "B+","B","B-","CCC+","CCC","CCC-","CC","C","D"]
MR = ["Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3","Ba1","Ba2","Ba3",
      "B1","B2","B3","Caa1","Caa2","Caa3","Ca","C","D"]
spr_map = {g: i + 1 for i, g in enumerate(SPR)}
mr_map = {g: i + 1 for i, g in enumerate(MR)}

# panel
panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

# issue link: first matching record in file order
iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
iss = iss.dropna(subset=["issue_id"]).drop_duplicates("cusip", keep="first")
iss = iss[["cusip", "issue_id"]]
iss["issue_id"] = iss["issue_id"].astype("float64")
panel = panel.merge(iss, on="cusip", how="left")

# ratings
rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
rt["row"] = np.arange(len(rt))
rt["rating_type"] = rt["rating_type"].astype(str).str.strip().str.upper()
rt = rt[rt["rating_type"].isin(["SPR", "MR"])]
rt = rt[rt["issue_id"].isin(panel["issue_id"].dropna().unique())]
rt["rating"] = rt["rating"].astype(object).where(rt["rating"].notna(), None)
rt["lab"] = rt["rating"].map(lambda x: x.strip() if isinstance(x, str) else None)
rt["rdate"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
rt = rt.dropna(subset=["rdate", "lab"])


def agency(typ, mp, wd):
    r = rt[rt["rating_type"] == typ].copy()
    code = r["lab"].map(mp)
    is_wd = r["lab"].isin(wd)
    r["code"] = np.where(is_wd, 0.0, code.astype(float))
    r = r.dropna(subset=["code"])
    r = r.sort_values(["issue_id", "rdate", "row"])
    r = r.drop_duplicates(["issue_id", "rdate"], keep="last")
    r = r[["issue_id", "rdate", "code"]].sort_values("rdate")
    left = panel[["cusip", "date", "issue_id"]].dropna(subset=["issue_id"]).sort_values("date")
    m = pd.merge_asof(left, r, left_on="date", right_on="rdate", by="issue_id",
                      direction="backward", allow_exact_matches=True)
    v = m["code"].where(m["code"] > 0, np.nan)
    return pd.DataFrame({"cusip": m["cusip"], "date": m["date"], "v": v})


sp = agency("SPR", spr_map, {"NR"}).rename(columns={"v": "sp"})
mo = agency("MR", mr_map, {"NR", "WR"}).rename(columns={"v": "mo"})

out = panel[["cusip", "date"]].merge(sp, on=["cusip", "date"], how="left") \
                              .merge(mo, on=["cusip", "date"], how="left")
out["value"] = out["sp"].where(out["sp"].notna(), out["mo"]).astype("float64")
out = out[["cusip", "date", "value"]]
out["date"] = out["date"].astype("datetime64[ns]")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
