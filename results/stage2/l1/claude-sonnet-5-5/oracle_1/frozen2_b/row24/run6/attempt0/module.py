import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

W = 60
MINOBS = 12

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan
df = df.drop(columns="ret_vw")

# one row per bond-month (keep last)
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# calendar month index
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
df["m"] = df["m"] - df["m"].min()
T = int(df["m"].max()) + 1

codes, uniq = pd.factorize(df["cusip"])
df["c"] = codes
C = len(uniq)

mat = np.full((C, T), np.nan)
mat[df["c"].to_numpy(), df["m"].to_numpy()] = df["ret"].to_numpy()

out = np.full((C, T), np.nan)
CH = 1500
for s in range(0, C, CH):
    blk = mat[s:s + CH]
    pad = np.concatenate([np.full((blk.shape[0], W - 1), np.nan), blk], axis=1)
    win = sliding_window_view(pad, W, axis=1)  # (n, T, W)
    obs = ~np.isnan(win)
    n = obs.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(win, axis=2) / n
        d = np.where(obs, win - mean[:, :, None], 0.0)
        m2 = (d ** 2).sum(axis=2) / n
        m3 = (d ** 3).sum(axis=2) / n
        sk = m3 / m2 ** 1.5
    valid = (n >= MINOBS) & obs[:, :, -1] & (m2 > 1e-20)
    out[s:s + CH] = np.where(valid, sk, np.nan)

df["value"] = out[df["c"].to_numpy(), df["m"].to_numpy()]
res = df[["cusip", "date", "value"]].copy()
res["value"] = res["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
