import os
import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan

# one row per bond-month
df = df.drop_duplicates(["key", "date"], keep="last")

# calendar month index
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
mmin, mmax = int(df["m"].min()), int(df["m"].max())
full = np.arange(mmin, mmax + 1)

wide = df.pivot(index="m", columns="key", values="ret_vw").reindex(full)
# 60 calendar months ending at t (t inclusive), min 12 observations
sk = wide.rolling(window=60, min_periods=12).skew()

long = sk.stack(future_stack=True) if hasattr(sk, "stack") else sk.stack()
long = long.rename("value").reset_index()
long.columns = ["m", "key", "value"]

out = df[["cusip", "key", "date", "m"]].merge(long, on=["key", "m"], how="left")
out["value"] = out["value"].astype("float64")
out.loc[~np.isfinite(out["value"]), "value"] = np.nan
out = out[["cusip", "date", "value"]].reset_index(drop=True)
out["cusip"] = out["cusip"].astype(str)

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
