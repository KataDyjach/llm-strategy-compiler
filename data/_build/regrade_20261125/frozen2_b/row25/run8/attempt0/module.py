import numpy as np
import pandas as pd
import os

o = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
o["cusip"] = o["cusip"].astype(str).str.strip().str.upper()
o["date"] = pd.to_datetime(o["date"]).astype("datetime64[ns]")
o = o.dropna(subset=["cusip", "date"])
o = o.drop_duplicates(["cusip", "date"], keep="last")

o["oas"] = o["oas"].where(np.isfinite(o["oas"]))
cur = o[["cusip", "date", "oas"]].copy()

# prior: OAS at t-6 calendar months, keyed to date t
prev = o[["cusip", "date", "oas"]].copy()
prev["date"] = (prev["date"] + pd.offsets.MonthEnd(0) + pd.DateOffset(months=6)) + pd.offsets.MonthEnd(0)
prev = prev.rename(columns={"oas": "oas_lag"})

m = cur.merge(prev, on=["cusip", "date"], how="left")
val = np.log(np.maximum(m["oas_lag"].to_numpy(float), 1e-4)) - np.log(np.maximum(m["oas"].to_numpy(float), 1e-4))
m["value"] = val  # NaN where either OAS is missing
m.loc[~np.isfinite(m["value"]), "value"] = np.nan

out = m[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
