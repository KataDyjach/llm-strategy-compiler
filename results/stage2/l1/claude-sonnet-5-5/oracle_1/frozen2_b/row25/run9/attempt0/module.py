import numpy as np
import pandas as pd
import os

# Read only the needed columns
oas = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
pan = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])

oas["cusip"] = oas["cusip"].astype(str).str.strip().str.upper()
pan["cusip"] = pan["cusip"].astype(str).str.strip().str.upper()

oas["date"] = pd.to_datetime(oas["date"]).dt.as_unit("ns")
pan["date"] = pd.to_datetime(pan["date"]).dt.as_unit("ns")

# Month index for exact calendar-month matching
oas["m"] = oas["date"].dt.year * 12 + oas["date"].dt.month
oas = oas.dropna(subset=["oas"])
oas = oas.drop_duplicates(["cusip", "m"], keep="last")

# Key universe: union of panel and OAS bond-months
keys = pd.concat([pan[["cusip", "date"]], oas[["cusip", "date"]]], ignore_index=True)
keys = keys.drop_duplicates(["cusip", "date"]).reset_index(drop=True)
keys["m"] = keys["date"].dt.year * 12 + keys["date"].dt.month

cur = oas[["cusip", "m", "oas"]].rename(columns={"oas": "oas_t"})
lag = oas[["cusip", "m", "oas"]].copy()
lag["m"] = lag["m"] + 6          # OAS at t-6 aligned to month t
lag = lag.rename(columns={"oas": "oas_l"})

df = keys.merge(cur, on=["cusip", "m"], how="left").merge(lag, on=["cusip", "m"], how="left")

floor = 0.0001
val = np.log(np.maximum(df["oas_l"].astype(float), floor)) - np.log(np.maximum(df["oas_t"].astype(float), floor))
# NaN propagates when either OAS is missing
df["value"] = val.astype("float64")

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
