import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan
d = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["m"] = d.dt.year * 12 + d.dt.month - 1
df["date"] = d

# one row per (key, month): prefer rows with an observed return
df = df.sort_values(["key", "m", "ret"], na_position="first")
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

codes, uniques = np.unique(df["key"].values, return_inverse=True)[0:0] or (None, None)
keys_u, kidx = np.unique(df["key"].values, return_inverse=True)
m0 = int(df["m"].min())
m1 = int(df["m"].max())
nm = m1 - m0 + 1
nk = len(keys_u)

mat = np.full((nm, nk), np.nan, dtype=np.float64)
mat[df["m"].values - m0, kidx] = df["ret"].values

W = pd.DataFrame(mat)
sd = W.rolling(window=24, min_periods=12).std(ddof=1).values  # NaNs skipped; count >= 12

val = sd[df["m"].values - m0, kidx]
val = np.where(np.isnan(df["ret"].values), np.nan, val)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
