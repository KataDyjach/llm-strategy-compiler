import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["ret_vw"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)

# one row per bond-month (keep last)
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

keys, kidx = np.unique(df["key"].values, return_inverse=True)
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1
mat = np.full((len(keys), nm), np.nan)
mi = (df["m"].values - mmin).astype(int)
mat[kidx, mi] = df["ret_vw"].values
mat[~np.isfinite(mat)] = np.nan

W, MINOBS = 24, 12
vol = np.full((len(keys), nm), np.nan)
for t in range(nm):
    lo = max(0, t - W + 1)
    w = mat[:, lo:t + 1]
    n = np.sum(~np.isnan(w), axis=1)
    ok = n >= MINOBS
    if not ok.any():
        continue
    ws = w[ok]
    nn = n[ok]
    mean = np.nansum(ws, axis=1) / nn
    dev = ws - mean[:, None]
    ss = np.nansum(dev * dev, axis=1)
    vol[ok, t] = np.sqrt(ss / (nn - 1))

df["value"] = vol[kidx, mi]
out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
    "value": df["value"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
