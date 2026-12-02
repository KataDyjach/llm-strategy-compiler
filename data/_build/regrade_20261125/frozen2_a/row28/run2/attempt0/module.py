import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

W = 36
MINOBS = 12

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
df["ex"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df.loc[~np.isfinite(df["ex"]), "ex"] = np.nan
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

keys, kidx = np.unique(df["key"].values, return_inverse=True)
mmin, mmax = int(df["m"].min()), int(df["m"].max())
T = mmax - mmin + 1
N = len(keys)
mi = (df["m"].values - mmin).astype(np.int64)

# padded matrix: W-1 leading NaN columns so every window ending at t is full
mat = np.full((N, T + W - 1), np.nan)
mat[kidx, mi + W - 1] = df["ex"].values

res = np.full((N, T), np.nan)
CH = 1500
for s in range(0, N, CH):
    blk = mat[s:s + CH]
    win = sliding_window_view(blk, W, axis=1)  # (n, T, W)
    filled = np.where(np.isnan(win), np.inf, win)
    srt = np.sort(filled, axis=2)
    cnt = np.isfinite(win).sum(axis=2)
    second = srt[:, :, 1]
    out = np.where(cnt >= MINOBS, second, np.nan)
    res[s:s + CH] = out

df["value"] = res[kidx, mi]
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["cusip"] = out["cusip"].astype(str)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
