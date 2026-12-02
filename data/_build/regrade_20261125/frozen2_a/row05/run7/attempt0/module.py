import numpy as np
import pandas as pd

cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "ebitda"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
a1["src"] = 0
a2["src"] = 1
a = pd.concat([a1, a2], ignore_index=True)

# Resolve duplicate GVKEY-datadate rows: prefer primary links, then coalesce
# the first non-missing value per item.
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
a["prio"] = a["LINKPRIM"].map(prio).fillna(4)
a = a.sort_values(["GVKEY", "datadate", "src", "prio"], kind="mergesort")
a = a.groupby(["GVKEY", "datadate"], as_index=False)[["dlc", "dltt", "ebitda"]].first()

dd = pd.to_datetime(a["datadate"])
a["mi"] = dd.dt.year * 12 + dd.dt.month - 1
a["start"] = a["mi"] + 6  # first usable month

# Gross debt = short-term + long-term. If one component is missing, treat it as zero.
debt = a[["dlc", "dltt"]].sum(axis=1, min_count=1)
eb = a["ebitda"]
ratio = debt / eb
# Ratio is not meaningful for non-positive EBITDA
ratio = ratio.where(eb > 0)
ratio = ratio.replace([np.inf, -np.inf], np.nan)
a["value"] = ratio

acc = a[["GVKEY", "start", "value"]].sort_values(["start", "GVKEY"]).reset_index(drop=True)
acc["GVKEY"] = acc["GVKEY"].astype("int64")
acc["acc_start"] = acc["start"]

lk = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(lk["date"])
lk["date"] = d.dt.to_period("M").dt.to_timestamp("M").dt.normalize()
lk["mi"] = d.dt.year * 12 + d.dt.month - 1
lk = lk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

lk["value"] = np.nan
ok = lk["gvkey"].notna()
left = lk.loc[ok, ["mi", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left["idx"] = left.index
left = left.sort_values("mi", kind="mergesort")
m = pd.merge_asof(left, acc.rename(columns={"GVKEY": "gvkey"}),
                  left_on="mi", right_on="start", by="gvkey",
                  direction="backward")
# Latest usable fiscal year must still be within its 12-month window
valid = (m["mi"] - m["acc_start"]) <= 11
m["value"] = m["value"].where(valid)
lk.loc[m["idx"].values, "value"] = m["value"].values

out = lk[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
