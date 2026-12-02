import numpy as np
import pandas as pd
import os

S = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
     "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]
MAP = {k: i + 1 for i, k in enumerate(S)}
# Moody's scale
M = ["AAA", "AA1", "AA2", "AA3", "A1", "A2", "A3", "BAA1", "BAA2", "BAA3",
     "BA1", "BA2", "BA3", "B1", "B2", "B3", "CAA1", "CAA2", "CAA3", "CA", "C"]
for i, k in enumerate(M):
    MAP[k] = i + 1
for k in ["SD", "DD", "RD", "DEFAULT"]:
    MAP[k] = 22
MAP["CCC+"] = 17

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object)
panel = panel[panel["cusip"].notna()].copy()
panel["cusip"] = panel["cusip"].astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
iss = iss[iss["complete_cusip"].notna()].copy()
iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
iss = iss.sort_values(["cusip", "issue_id"]).drop_duplicates("cusip")[["cusip", "issue_id"]]
panel = panel.merge(iss, on="cusip", how="left")

rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
rt = rt[rt["issue_id"].notna() & rt["rating_date"].notna() & rt["rating"].notna()].copy()
r = rt["rating"].astype(str).str.strip().str.upper()
rt["num"] = r.map(MAP)
rt.loc[r.isin(["NR", "NA", "N/A", "WR", "WD", "NM"]), "num"] = np.nan  # not rated: ends coverage
rt = rt[rt["num"].notna() | r.isin(["NR", "NA", "N/A", "WR", "WD", "NM"])]
rt["rdate"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
rt = rt[rt["rdate"].notna()]
rt["rating_type"] = rt["rating_type"].astype(str).str.strip().str.upper()
rt["rtype"] = rt["rating_type"].replace({"SNP": "SPR"})
rt = rt[rt["rtype"].isin(["SPR", "MR", "FR", "DPR"])]

left = panel[panel["issue_id"].notna()][["cusip", "date", "issue_id"]].sort_values("date")
cols = []
for t in ["SPR", "MR", "FR", "DPR"]:
    x = rt[rt["rtype"] == t][["issue_id", "rdate", "num"]].sort_values("rdate", kind="stable")
    if x.empty:
        continue
    m = pd.merge_asof(left, x, left_on="date", right_on="rdate", by="issue_id",
                      direction="backward")
    left[t] = m["num"].values
    cols.append(t)

left["value"] = left[cols].mean(axis=1, skipna=True) if cols else np.nan
out = panel[["cusip", "date"]].merge(left[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out["cusip"] = out["cusip"].astype(str)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
