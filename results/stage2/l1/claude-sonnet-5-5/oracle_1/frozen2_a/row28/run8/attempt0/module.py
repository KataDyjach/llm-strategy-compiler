import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

W = 36
MINOBS = 12

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object).astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
df["ex"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")

# one row per bond-month
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["key"])
mmin, mmax = int(df["m"].min()), int(df["m"].max())
T = mmax - mmin + 1
N = len(uniq)
ti = (df["m"].values - mmin).astype(int)

# Pad W-1 months in front so every window is full length on the calendar grid
res_val = np.full(len(df), np.nan)
CH = 2000
order = np.argsort(codes, kind="stable")
sc = codes[order]
bounds = np.searchsorted(sc, np.arange(0, N + CH, CH))
for ci in range(0, N, CH):
    lo, hi = ci, min(ci + CH, N)
    a, b = np.searchsorted(sc, lo), np.searchsorted(sc, hi)
    idx = order[a:b]
    if len(idx) == 0:
        continue
    M = np.full((hi - lo, T + W - 1), np.nan)
    M[codes[idx] - lo, ti[idx] + W - 1] = df["ex"].values[idx]
    win = sliding_window_view(M, W, axis=1)  # (n, T, W)
    cnt = np.sum(~np.isnan(win), axis=2)
    part = np.partition(win, 1, axis=2)  # NaN sorted to end
    second = part[:, :, 1]
    second = np.where(cnt >= MINOBS, second, np.nan)
    res_val[idx] = second[codes[idx] - lo, ti[idx]]

out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"], "value": res_val.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
