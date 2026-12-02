import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["gvkey"] = link["gvkey"].astype("Int64")

cols = ["GVKEY", "LINKPRIM", "datadate", "sale", "ebitda"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
acc = pd.concat([a1, a2], ignore_index=True)
acc["datadate"] = pd.to_datetime(acc["datadate"])
acc["complete"] = (acc["sale"].notna() & acc["ebitda"].notna()).astype(int)
acc["prank"] = acc["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
# one record per firm-fiscal year: prefer complete rows, then primary links
acc = acc.sort_values(["GVKEY", "datadate", "complete", "prank"],
                      ascending=[True, True, False, True])
acc = acc.drop_duplicates(["GVKEY", "datadate"], keep="first")
acc["ratio"] = np.where(acc["ebitda"].notna() & (acc["ebitda"] != 0) & acc["sale"].notna(),
                        (acc["sale"] - acc["ebitda"]) / acc["ebitda"], np.nan)
acc["ratio"] = acc["ratio"].replace([np.inf, -np.inf], np.nan)
acc["m0"] = acc["datadate"].dt.to_period("M") + 6

# expand each record over 12 usable months
parts = []
for k in range(12):
    p = acc[["GVKEY", "datadate", "ratio"]].copy()
    p["month"] = acc["m0"] + k
    parts.append(p)
exp = pd.concat(parts, ignore_index=True)
# latest fiscal year among those usable that month
exp = exp.sort_values(["GVKEY", "month", "datadate"])
exp = exp.drop_duplicates(["GVKEY", "month"], keep="last")
exp = exp.rename(columns={"GVKEY": "gvkey"})[["gvkey", "month", "ratio"]]
exp["gvkey"] = exp["gvkey"].astype("Int64")

out = link.merge(exp, on=["gvkey", "month"], how="left")
out["date"] = out["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out["value"] = out["ratio"].astype("float64")
out = out[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
