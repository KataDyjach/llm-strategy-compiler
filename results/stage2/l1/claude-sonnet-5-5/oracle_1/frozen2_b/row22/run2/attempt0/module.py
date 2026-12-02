import pandas as pd, numpy as np, os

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
iss = iss.dropna(subset=["issue_id"]).drop_duplicates("cusip", keep="first")[["cusip", "issue_id"]]
panel = panel.merge(iss, on="cusip", how="left")

# ratings
rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
rt["row"] = np.arange(len(rt))
rt["rating_type"] = rt["rating_type"].astype(str).str.strip().str.upper()
rt = rt[rt["rating_type"].isin(["SPR", "MR"]) & rt["issue_id"].isin(iss["issue_id"].unique())].copy()
rt["rating"] = rt["rating"].astype(str).str.strip()
rt["rdate"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
rt = rt.dropna(subset=["rdate", "issue_id"])


def build(kind):
    d = rt[rt["rating_type"] == kind].copy()
    if kind == "SPR":
        m = spr_map
        wd = {"NR"}
    else:
        m = mr_map
        wd = {"NR", "WR"}
    val = d["rating"].map(m)
    iswd = d["rating"].isin(wd)
    d["val"] = val.astype(float)
    d = d[val.notna() | iswd]  # eligible actions only; withdrawals keep NaN
    d = d.sort_values(["rdate", "row"], kind="stable")
    return d[["issue_id", "rdate", "val"]]


left = panel.dropna(subset=["issue_id"])[["issue_id", "date"]].drop_duplicates().sort_values("date")
for kind, name in [("SPR", "sp"), ("MR", "mo")]:
    d = build(kind)
    r = d.rename(columns={"val": name}).sort_values("rdate", kind="stable")
    left = pd.merge_asof(left.sort_values("date"), r, left_on="date", right_on="rdate",
                         by="issue_id", direction="backward").drop(columns=["rdate"])

left["value"] = left["sp"].where(left["sp"].notna(), left["mo"])
out = panel.merge(left[["issue_id", "date", "value"]], on=["issue_id", "date"], how="left")
out = out[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
