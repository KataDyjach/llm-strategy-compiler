import os
import numpy as np
import pandas as pd

INP = "/inputs/"
OUT = "/output/"

# ---- bond-month keys and gvkey link ----
link = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link = link.drop_duplicates(["cusip", "month"], keep="first").reset_index(drop=True)

# ---- annual accounts (USD + CAD; ratio is currency-free) ----
cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "ebitda"]
a = pd.concat([
    pd.read_parquet(INP + "ccm_annual.parquet", columns=cols),
    pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=cols),
], ignore_index=True)
a["datadate"] = pd.to_datetime(a["datadate"])
a["has_debt"] = a[["dlc", "dltt"]].notna().any(axis=1)
a["complete"] = (a["has_debt"] & a["ebitda"].notna()).astype(int)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
a["prio"] = a["LINKPRIM"].map(prio).fillna(4)
# one row per gvkey-datadate: prefer complete rows, then primary links
a = a.sort_values(["GVKEY", "datadate", "complete", "prio"],
                  ascending=[True, True, False, True])
a = a.drop_duplicates(["GVKEY", "datadate"], keep="first")

debt = a[["dlc", "dltt"]].sum(axis=1, min_count=1)
eb = a["ebitda"]
val = debt / eb
val = val.where(eb > 0)          # non-positive EBITDA: ratio not meaningful
a["val"] = val.replace([np.inf, -np.inf], np.nan)
a["dmonth"] = a["datadate"].dt.to_period("M")

# usable for 12 calendar months starting 6 months after fiscal year end
rows = []
for k in range(6, 18):
    t = a[["GVKEY", "datadate", "val"]].copy()
    t["month"] = a["dmonth"] + k
    rows.append(t)
exp = pd.concat(rows, ignore_index=True)
exp = exp.sort_values(["GVKEY", "month", "datadate"])
exp = exp.drop_duplicates(["GVKEY", "month"], keep="last")  # newest fiscal year
exp = exp.rename(columns={"GVKEY": "gvkey"})[["gvkey", "month", "val"]]

link["gvkey"] = link["gvkey"].astype("Int64")
has = link["gvkey"].notna()
l1 = link[has].copy()
l1["gvkey"] = l1["gvkey"].astype("int64")
m = l1.merge(exp, on=["gvkey", "month"], how="left")
m = m[["cusip", "month", "val"]]

res = link[["cusip", "month"]].merge(m, on=["cusip", "month"], how="left")
res["date"] = res["month"].dt.to_timestamp(how="end").dt.normalize()
res["date"] = res["date"].astype("datetime64[ns]")
res["value"] = res["val"].astype("float64")
res = res[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])

os.makedirs(OUT, exist_ok=True)
res.to_parquet(OUT + "result.parquet", index=False)
