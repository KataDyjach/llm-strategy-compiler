import pandas as pd
import numpy as np

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# Floor at one basis point, applied separately at each date; NaN stays NaN
df["lo"] = np.log(np.maximum(df["oas"], 0.0001))
df.loc[df["oas"].isna(), "lo"] = np.nan

# Lagged OAS: the exact calendar month 6 months earlier
lag = df[["cusip", "date", "lo"]].copy()
lag["date"] = (lag["date"] + pd.offsets.MonthEnd(0) + pd.DateOffset(months=6)) + pd.offsets.MonthEnd(0)
lag = lag.rename(columns={"lo": "lo_lag"})

out = df[["cusip", "date", "lo"]].merge(lag, on=["cusip", "date"], how="left")
out["value"] = (out["lo_lag"] - out["lo"]).astype("float64")
out = out[["cusip", "date", "value"]]

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
