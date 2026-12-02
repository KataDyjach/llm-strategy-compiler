import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"].values), "ret_vw"] = np.nan

# one row per bond-month
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# calendar month index
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1

codes, uniques = pd.factorize(df["cusip"])
mi = (df["m"].values - mmin).astype(int)

arr = np.full((nm, len(uniques)), np.nan)
arr[mi, codes] = df["ret_vw"].values

# 24 calendar-month window ending at t, at least 12 observed returns
wide = pd.DataFrame(arr)
vol = wide.rolling(window=24, min_periods=12).std(ddof=1).values

df["value"] = vol[mi, codes].astype("float64")

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
