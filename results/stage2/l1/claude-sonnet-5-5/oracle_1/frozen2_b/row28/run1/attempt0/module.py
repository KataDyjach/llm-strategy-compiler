import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["mi"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
df = df.drop_duplicates(["key", "mi"], keep="last").reset_index(drop=True)

df["cr"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")

codes, uniq = pd.factorize(df["key"])
m0 = df["mi"].min()
T = int(df["mi"].max() - m0 + 1)
mi = (df["mi"] - m0).to_numpy()
nb = len(uniq)

M = np.full((nb, T), np.nan)
M[codes, mi] = df["cr"].to_numpy()

W = 36
MINOBS = 12
res = np.full((nb, T), np.nan)
pad = np.full((nb, W - 1), np.nan)
Mp = np.hstack([pad, M])

chunk = 1000
for s in range(0, nb, chunk):
    e = min(nb, s + chunk)
    win = sliding_window_view(Mp[s:e], W, axis=1)  # (n, T, W)
    fin = np.isfinite(win)
    cnt = fin.sum(axis=2)
    arr = np.where(fin, win, np.inf)
    second = np.partition(arr, 1, axis=2)[:, :, 1]
    ok = (cnt >= MINOBS) & np.isfinite(M[s:e]) & np.isfinite(second)
    res[s:e] = np.where(ok, second, np.nan)

df["value"] = res[codes, mi].astype("float64")
out = df[["cusip", "date", "value"]].copy()
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
