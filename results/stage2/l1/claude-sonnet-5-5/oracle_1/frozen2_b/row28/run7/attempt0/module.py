import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
df["ex"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")

# one row per bond-month (keep last)
df = df.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["cusip"])
mmin, mmax = int(df["m"].min()), int(df["m"].max())
T = mmax - mmin + 1
N = len(uniq)
ti = (df["m"].values - mmin).astype(np.int64)

W = 36
PAD = W - 1
M = np.full((T + PAD, N), np.nan)
M[ti + PAD, codes] = df["ex"].values  # padded at the top

res = np.full((T, N), np.nan)
for t in range(T):
    win = M[t:t + W]                      # months t-35..t (padded index)
    obs = ~np.isnan(win)
    cnt = obs.sum(axis=0)
    cur = obs[-1]
    ok = (cnt >= 12) & cur
    if not ok.any():
        continue
    idx = np.where(ok)[0]
    sub = np.where(np.isnan(win[:, idx]), np.inf, win[:, idx])
    part = np.partition(sub, 1, axis=0)
    res[t, idx] = part[1]

df["value"] = res[ti, codes]
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
