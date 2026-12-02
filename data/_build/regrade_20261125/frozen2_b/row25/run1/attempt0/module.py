import os
import numpy as np
import pandas as pd

o = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
o["cusip"] = o["cusip"].astype(str).str.strip().str.upper()
o["date"] = pd.to_datetime(o["date"]).astype("datetime64[ns]")
o["oas"] = o["oas"].astype("float64")
o.loc[~np.isfinite(o["oas"]), "oas"] = np.nan

# one row per bond-month (keep the last observation, preferring observed OAS)
o = o.sort_values(["cusip", "date", "oas"], na_position="first")
o = o.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

o["m"] = o["date"].dt.year * 12 + o["date"].dt.month
cur = o[["cusip", "m", "oas"]]
lag = cur.copy()
lag["m"] = lag["m"] + 6          # OAS at t-6 is aligned to month t
lag = lag.rename(columns={"oas": "oas_lag"})
o = o.merge(lag, on=["cusip", "m"], how="left")

floor = 0.0001
val = np.log(np.maximum(o["oas_lag"], floor)) - np.log(np.maximum(o["oas"], floor))
val = val.where(o["oas"].notna() & o["oas_lag"].notna())

out = pd.DataFrame({
    "cusip": o["cusip"].astype(str),
    "date": o["date"],
    "value": val.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
