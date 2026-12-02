import os
import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["oas"] = df["oas"].astype("float64")
df.loc[~np.isfinite(df["oas"]), "oas"] = np.nan

# one value per bond-month (keep last observed non-missing if duplicates)
df = df.sort_values(["cusip", "date", "oas"], na_position="first")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# Lagged OAS: value observed at t-6 calendar months, aligned to month t
lag = df[["cusip", "date", "oas"]].copy()
lag["date"] = lag["date"] + pd.offsets.MonthEnd(6)
lag = lag.rename(columns={"oas": "oas_lag"})

m = df.merge(lag, on=["cusip", "date"], how="left")
floor = 0.0001
cur = np.log(np.maximum(m["oas"].to_numpy(), floor))
old = np.log(np.maximum(m["oas_lag"].to_numpy(), floor))
val = old - cur  # NaN propagates if either is missing
m["value"] = val.astype("float64")

out = m[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
