import pandas as pd
import numpy as np
import os

IN = "/inputs/"
cols = ["GVKEY", "LINKPRIM", "datadate", "sale", "ebitda"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
acc = pd.concat([a1, a2], ignore_index=True)
acc["datadate"] = pd.to_datetime(acc["datadate"])

# resolve duplicate gvkey-datadate rows: prefer complete rows, then primary links
acc["complete"] = (acc["sale"].notna() & acc["ebitda"].notna()).astype(int)
prim = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["pr"] = acc["LINKPRIM"].map(prim).fillna(4)
acc = acc.sort_values(["GVKEY", "datadate", "complete", "pr"],
                      ascending=[True, True, False, True])
acc = acc.drop_duplicates(["GVKEY", "datadate"], keep="first")

# operating leverage = (sale - ebitda) / ebitda; undefined if ebitda <= 0
e = acc["ebitda"]
acc["ol"] = np.where(e > 0, (acc["sale"] - e) / e.where(e > 0), np.nan)

# usable window: months M+6 ... M+17 (12 calendar months)
acc["p0"] = acc["datadate"].dt.to_period("M") + 6
rows = []
for k in range(12):
    t = acc[["GVKEY", "datadate", "ol"]].copy()
    t["obs"] = acc["p0"] + k
    rows.append(t)
ex = pd.concat(rows, ignore_index=True)
ex = ex.sort_values(["GVKEY", "obs", "datadate"])
ex = ex.drop_duplicates(["GVKEY", "obs"], keep="last")  # latest fiscal year usable
ex = ex[["GVKEY", "obs", "ol"]]

lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"])
lk["obs"] = lk["date"].dt.to_period("M")
lk["date"] = lk["obs"].dt.to_timestamp(how="end").dt.normalize()
lk["date"] = lk["date"].astype("datetime64[ns]")
lk = lk.drop_duplicates(["cusip", "date"], keep="first")
lk["GVKEY"] = lk["gvkey"].astype("Int64")
ex["GVKEY"] = ex["GVKEY"].astype("Int64")

m = lk.merge(ex, on=["GVKEY", "obs"], how="left")
out = m[["cusip", "date", "ol"]].rename(columns={"ol": "value"})
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"])

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
