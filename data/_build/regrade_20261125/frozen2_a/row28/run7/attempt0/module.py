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
df["m"] = (df["date"].dt.year * 12 + df["date"].dt.month - 1).astype(np.int64)
df["x"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df.loc[~np.isfinite(df["x"]), "x"] = np.nan

df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["key"])
mmin, mmax = int(df["m"].min()), int(df["m"].max())
T = mmax - mmin + 1
N = len(uniq)
r = (df["m"].values - mmin).astype(np.int64) + (W - 1)

mat = np.full((T + W - 1, N), np.nan)
mat[r, codes] = df["x"].values

out = np.full((T, N), np.nan)
CH = 1500
for s in range(0, N, CH):
    e = min(N, s + CH)
    blk = mat[:, s:e]
    win = sliding_window_view(blk, W, axis=0)  # (T, n, W)
    srt = np.sort(win, axis=2)  # NaN last
    cnt = np.sum(~np.isnan(win), axis=2)
    second = srt[:, :, 1]
    second = np.where(cnt >= MINOBS, second, np.nan)
    out[:, s:e] = second
    del win, srt, cnt, second

vals = out[r - (W - 1), codes]
res = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
