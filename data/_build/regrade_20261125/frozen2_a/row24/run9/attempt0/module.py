import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan
df = df.drop_duplicates(["cusip", "date"], keep="last")

wide = df.pivot(index="date", columns="cusip", values="ret_vw")
grid = pd.date_range(wide.index.min(), wide.index.max(), freq="ME")
wide = wide.reindex(grid)

# 60 calendar-month window ending at t, at least 12 observed returns.
# Bias-adjusted sample skewness (pandas convention).
sk = wide.rolling(window=60, min_periods=12).skew()
sk = sk.replace([np.inf, -np.inf], np.nan)

long = sk.stack(future_stack=True) if hasattr(sk, "stack") else sk.stack()
long = long.rename("value").reset_index()
long.columns = ["date", "cusip", "value"]

out = df[["cusip", "date"]].merge(long, on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out = out[["cusip", "date", "value"]]

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
