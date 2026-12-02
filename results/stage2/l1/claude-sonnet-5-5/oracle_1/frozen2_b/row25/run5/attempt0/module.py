import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
oas = df["oas"].astype("float64")
oas[~np.isfinite(oas)] = np.nan
df["oas"] = oas

# one row per bond-month: keep the last observed OAS
df = df.sort_values(["cusip", "date"])
obs = df.dropna(subset=["oas"]).drop_duplicates(["cusip", "date"], keep="last")

# integer month index for exact calendar-month matching
def midx(d):
    return (d.dt.year * 12 + d.dt.month).astype("int64")

obs = obs.assign(m=midx(obs["date"]))
lag = obs[["cusip", "m", "oas"]].copy()
lag["m"] = lag["m"] + 6
lag = lag.rename(columns={"oas": "oas_lag"})

keys = df[["cusip", "date"]].drop_duplicates(["cusip", "date"]).copy()
keys["m"] = midx(keys["date"])
keys = keys.merge(obs[["cusip", "m", "oas"]], on=["cusip", "m"], how="left")
keys = keys.merge(lag, on=["cusip", "m"], how="left")

floor = 0.0001
val = np.log(np.maximum(keys["oas_lag"].to_numpy(), floor)) - np.log(np.maximum(keys["oas"].to_numpy(), floor))
# np.maximum propagates NaN, so missing at either date gives NaN
keys["value"] = val.astype("float64")

out = keys[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
