import pandas as pd
import numpy as np

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1

# one row per bond-month (prefer observed return, keep last)
df = df.sort_values(["cusip", "m", "ret_vw"], na_position="first")
df = df.drop_duplicates(["cusip", "m"], keep="last")

base = df[["cusip", "m", "date", "ret_vw"]].copy()
base = base.rename(columns={"ret_vw": "r0"})
acc = np.zeros(len(base))
valid = base["r0"].notna().values
for k in range(1, 6):
    lag = df[["cusip", "m", "ret_vw"]].copy()
    lag["m"] = lag["m"] + k  # return at month s appears at month s+k
    lag = lag.rename(columns={"ret_vw": "rk"})
    tmp = base[["cusip", "m"]].merge(lag, on=["cusip", "m"], how="left")
    v = tmp["rk"].values
    valid &= ~np.isnan(v)
    acc = acc + np.nan_to_num(v)

base["value"] = np.where(valid, acc, np.nan)
out = base[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
