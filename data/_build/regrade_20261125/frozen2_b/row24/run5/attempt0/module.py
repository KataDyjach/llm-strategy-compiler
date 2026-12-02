import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df = df[["cusip", "key", "date", "m", "ret"]]
# one row per bond-month; prefer rows with observed return, keep last
df = df.sort_values(["key", "m"], kind="mergesort")
df = df.drop_duplicates(["key", "m"], keep="last")

keys, kidx = np.unique(df["key"].values, return_inverse=True)
mmin, mmax = df["m"].min(), df["m"].max()
nm = mmax - mmin + 1
W = 60
nb = len(keys)
mi = (df["m"].values - mmin).astype(int)
dense = np.full((nm + W - 1, nb), np.nan)
dense[mi + W - 1, kidx] = df["ret"].values

res = np.full((nm, nb), np.nan)
CH = 400
for s in range(0, nb, CH):
    blk = dense[:, s:s + CH]
    win = sliding_window_view(blk, W, axis=0)  # (nm, c, W)
    obs = ~np.isnan(win)
    n = obs.sum(axis=2)
    x = np.where(obs, win, 0.0)
    mean = x.sum(axis=2) / np.maximum(n, 1)
    d = np.where(obs, win - mean[:, :, None], 0.0)
    d2 = d * d
    m2 = d2.sum(axis=2) / np.maximum(n, 1)
    m3 = (d2 * d).sum(axis=2) / np.maximum(n, 1)
    msq = (x * x).sum(axis=2) / np.maximum(n, 1)
    ok = (n >= 12) & obs[:, :, -1] & (m2 > 1e-14 * msq) & (m2 > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sk = m3 / m2 ** 1.5
    res[:, s:s + CH] = np.where(ok, sk, np.nan)

vals = res[mi, kidx]
out = pd.DataFrame({"cusip": df["cusip"].values, "date": df["date"].values,
                    "value": vals.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
