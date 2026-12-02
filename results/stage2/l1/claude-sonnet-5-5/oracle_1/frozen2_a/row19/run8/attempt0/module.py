import pandas as pd
import numpy as np

cols = ["GVKEY", "LINKPRIM", "datadate", "sale", "ebitda"]
a = pd.concat([
    pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols),
    pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols),
], ignore_index=True)
a["GVKEY"] = a["GVKEY"].astype("int64")
pr = {"P": 0, "C": 1, "J": 2, "N": 3}
a["pr"] = a["LINKPRIM"].map(pr).fillna(9)
a["dd"] = pd.to_datetime(a["datadate"]).dt.to_period("M")
a = a.sort_values(["GVKEY", "dd", "pr"], kind="mergesort")
# first non-missing per column within (gvkey, datadate), primary link first
a = a.groupby(["GVKEY", "dd"], as_index=False)[["sale", "ebitda"]].first()
e = a["ebitda"].where(a["ebitda"] != 0)
a["value"] = (a["sale"] - a["ebitda"]) / e
a["value"] = a["value"].replace([np.inf, -np.inf], np.nan)

# expand to usable months: start = dd+6, twelve months
frames = []
for k in range(12):
    f = a[["GVKEY", "dd", "value"]].copy()
    f["m"] = f["dd"] + (6 + k)
    frames.append(f)
x = pd.concat(frames, ignore_index=True)
x = x.sort_values(["GVKEY", "m", "dd"]).drop_duplicates(["GVKEY", "m"], keep="last")
x = x[["GVKEY", "m", "value"]]

l = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
l["cusip"] = l["cusip"].astype(str).str.strip().str.upper()
l["m"] = pd.to_datetime(l["date"]).dt.to_period("M")
l["date"] = l["m"].dt.to_timestamp("M").astype("datetime64[ns]")
l["GVKEY"] = l["gvkey"].astype("float64")
x["GVKEY"] = x["GVKEY"].astype("float64")
r = l.merge(x, on=["GVKEY", "m"], how="left")
r = r[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])
r["value"] = r["value"].astype("float64")
import os
os.makedirs("/output", exist_ok=True)
r.to_parquet("/output/result.parquet", index=False)
