import os
import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)

# one row per bond-month (keep last; prefer an observed return)
df = df.sort_values(["key", "m", "ret"], na_position="first")
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

# factor = 1 + ret; any missing in the 5 months -> NaN
base = df[["key", "m"]].copy()
gross = df[["key", "m"]].copy()
gross["g"] = 1.0 + df["ret"]
prod = np.ones(len(df))
for k in range(1, 6):
    q = base.copy()
    q["m"] = q["m"] - k  # lookup key: row month t needs month t-k
    # month t-k's return: merge on (key, m - k)
    lag = gross.rename(columns={"g": "gl"})
    mg = q.merge(lag, on=["key", "m"], how="left")
    prod = prod * mg["gl"].to_numpy()
df["value"] = prod - 1.0
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
