import numpy as np
import pandas as pd

# ---------- scales ----------
sp_list = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
           "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]
sp_map = {k: i + 1 for i, k in enumerate(sp_list)}
sp_map.update({"SD": 22, "DD": 22, "DDD": 22, "RD": 22})
mo_list = ["AAA", "AA1", "AA2", "AA3", "A1", "A2", "A3", "BAA1", "BAA2", "BAA3",
           "BA1", "BA2", "BA3", "B1", "B2", "B3", "CAA1", "CAA2", "CAA3", "CA", "C"]
mo_map = {k: i + 1 for i, k in enumerate(mo_list)}
mo_map.update({"D": 22, "SD": 22})
# Moody's bare "Caa" -> 18 (middle CCC)
mo_map["CAA"] = 18

# ---------- panel ----------
panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

# ---------- link cusip -> issue_id ----------
iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
iss = iss.dropna(subset=["issue_id"])
cnt = iss.groupby("cusip")["issue_id"].nunique()
amb = set(cnt[cnt > 1].index)           # ambiguous link -> missing
iss = iss[~iss["cusip"].isin(amb)].drop_duplicates("cusip")[["cusip", "issue_id"]]
panel = panel.merge(iss, on="cusip", how="left")

# ---------- ratings ----------
rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
rt = rt[rt["issue_id"].isin(panel["issue_id"].dropna().unique())].copy()
rt["r"] = rt["rating"].astype(str).str.strip().str.upper()
rt["t"] = rt["rating_type"].astype(str).str.strip().str.upper()
rt["rdate"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
grp = rt["t"].map({"SPR": "SP", "SNP": "SP", "MR": "MD", "FR": "FI", "DPR": "FI"})
rt["g"] = grp
rt = rt.dropna(subset=["g", "rdate", "issue_id"])
rt["score"] = np.where(rt["g"] == "MD", rt["r"].map(mo_map), rt["r"].map(sp_map))
rt = rt.dropna(subset=["score"])  # NR / withdrawn / unmapped ignored (last real rating carried)
rt = rt.groupby(["issue_id", "g", "rdate"], as_index=False)["score"].mean()

# ---------- as-of merge per agency ----------
base = panel.dropna(subset=["issue_id"]).copy()
base = base.sort_values("date").reset_index(drop=True)
cols = []
for g in ["SP", "MD", "FI"]:
    sub = rt[rt["g"] == g][["issue_id", "rdate", "score"]].sort_values("rdate")
    m = pd.merge_asof(base[["issue_id", "date"]].sort_values("date"), sub,
                      left_on="date", right_on="rdate", by="issue_id",
                      direction="backward")
    base[g] = m["score"].values  # same sort order (date) as base
    cols.append(g)
base["value"] = base[cols].mean(axis=1, skipna=True)

out = panel.merge(base[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out = out[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
