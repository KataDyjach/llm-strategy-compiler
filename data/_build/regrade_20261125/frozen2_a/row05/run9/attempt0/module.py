import numpy as np
import pandas as pd

cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "ebitda"]
a = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
b = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
acc = pd.concat([a, b], ignore_index=True)
acc["gvkey"] = acc["GVKEY"].astype("int64")
acc["p"] = pd.to_datetime(acc["datadate"]).dt.year * 12 + pd.to_datetime(acc["datadate"]).dt.month - 1

# De-duplicate (gvkey, datadate): prefer the most complete row, then primary links
rank = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["lr"] = acc["LINKPRIM"].map(rank).fillna(4)
acc["has_e"] = acc["ebitda"].notna().astype(int)
acc["has_d"] = acc[["dlc", "dltt"]].notna().sum(axis=1)
acc = acc.sort_values(["gvkey", "p", "has_e", "has_d", "lr"],
                      ascending=[True, True, False, False, True])
acc = acc.drop_duplicates(["gvkey", "p"], keep="first")

# Debt-to-EBITDA: gross debt = dlc + dltt (missing component treated as zero if the other is present)
debt = acc[["dlc", "dltt"]].sum(axis=1, min_count=1)
e = acc["ebitda"]
ratio = np.where((e > 0) & debt.notna(), debt / e.where(e > 0), np.nan)
acc["ratio"] = ratio
acc["avail"] = acc["p"] + 6  # first usable month
acc = acc[["gvkey", "p", "avail", "ratio"]].sort_values("avail")

lk = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(lk["date"])
lk["date"] = d + pd.offsets.MonthEnd(0)
lk["obs"] = d.dt.year * 12 + d.dt.month - 1
lk = lk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = lk["gvkey"].notna()
q = lk.loc[has, ["gvkey", "obs"]].copy()
q["gvkey"] = q["gvkey"].astype("int64")
q["idx"] = q.index
q = q.sort_values("obs")
m = pd.merge_asof(q, acc, left_on="obs", right_on="avail", by="gvkey",
                  direction="backward")
m.loc[(m["obs"] - m["p"]) > 17, "ratio"] = np.nan  # usable 12 months from first usable month
m = m.set_index("idx")

lk["value"] = np.nan
lk.loc[m.index, "value"] = m["ratio"].values
out = lk[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
