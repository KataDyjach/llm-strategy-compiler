import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["oas"] = df["oas"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# month index for exact calendar-month matching
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month

lag = df[["cusip", "m", "oas"]].copy()
lag["m"] = lag["m"] + 6
lag = lag.rename(columns={"oas": "oas_lag"})

out = df.merge(lag, on=["cusip", "m"], how="left")
floor = 1e-4
cur = out["oas"].to_numpy()
prev = out["oas_lag"].to_numpy()
valid = ~np.isnan(cur) & ~np.isnan(prev)
val = np.full(len(out), np.nan)
val[valid] = np.log(np.maximum(prev[valid], floor)) - np.log(np.maximum(cur[valid], floor))
out["value"] = val

res = out[["cusip", "date", "value"]].copy()
res["cusip"] = res["cusip"].astype(str)
res["value"] = res["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
