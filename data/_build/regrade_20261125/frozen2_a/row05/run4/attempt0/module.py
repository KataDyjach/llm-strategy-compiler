import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- annual accounts ----------
cols_main = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "ebitda"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols_main)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols_main)
# The ratio is currency-neutral (numerator and denominator in the same currency),
# so CAD reporters need no FX conversion.
acc = pd.concat([a1, a2], ignore_index=True)
acc["GVKEY"] = acc["GVKEY"].astype("int64")
acc["datadate"] = pd.to_datetime(acc["datadate"], errors="coerce")
acc = acc.dropna(subset=["datadate"])

# Resolve duplicate (GVKEY, datadate) rows: keep the most complete row
# (across the inputs actually used), tie-break by link primacy.
acc["score"] = acc[["dlc", "dltt", "ebitda"]].notna().sum(axis=1)
acc["both"] = (acc["ebitda"].notna() & (acc["dlc"].notna() | acc["dltt"].notna())).astype(int)
prim_rank = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["pr"] = acc["LINKPRIM"].map(prim_rank).fillna(9)
acc = acc.sort_values(["GVKEY", "datadate", "both", "score", "pr"],
                      ascending=[True, True, False, False, True])
acc = acc.drop_duplicates(["GVKEY", "datadate"], keep="first")

debt = acc[["dlc", "dltt"]].sum(axis=1, min_count=1)
ebitda = acc["ebitda"]
ratio = debt / ebitda
ratio = ratio.where(ebitda > 0)          # non-positive EBITDA -> ratio not meaningful
ratio = ratio.replace([np.inf, -np.inf], np.nan)
acc["ratio"] = ratio

# month index of fiscal year end; usable from +6 months for 12 calendar months
acc["midx"] = acc["datadate"].dt.year * 12 + acc["datadate"].dt.month - 1
acc = acc[["GVKEY", "datadate", "midx", "ratio"]].sort_values(["GVKEY", "datadate"])

parts = []
for k in range(6, 18):
    t = acc[["GVKEY", "datadate", "midx", "ratio"]].copy()
    t["obs"] = t["midx"] + k
    parts.append(t)
exp = pd.concat(parts, ignore_index=True)
# latest fiscal year (newest datadate) wins when several are usable in a month
exp = exp.sort_values(["GVKEY", "obs", "datadate"]).drop_duplicates(["GVKEY", "obs"], keep="last")
exp = exp[["GVKEY", "obs", "ratio"]]

# ---------- link ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(lk["date"])
lk["obs"] = d.dt.year * 12 + d.dt.month - 1
lk["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
lk["GVKEY"] = lk["gvkey"].astype("Int64")
lk = lk.drop(columns="gvkey")
lk = lk.drop_duplicates(["cusip", "date"], keep="first")

has = lk["GVKEY"].notna()
left = lk[has].copy()
left["GVKEY"] = left["GVKEY"].astype("int64")
m = left.merge(exp, on=["GVKEY", "obs"], how="left")
val = m[["cusip", "date", "ratio"]].rename(columns={"ratio": "value"})

out = lk[["cusip", "date"]].merge(val, on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
