import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

keys, kidx = np.unique(df["key"].values, return_inverse=True)
mmin, mmax = int(df["m"].min()), int(df["m"].max())
T = mmax - mmin + 1
N = len(keys)
tidx = (df["m"].values - mmin).astype(int)

M = np.full((T, N), np.nan)
M[tidx, kidx] = df["ret"].values

W, MINOBS = 60, 12
out = np.full((T, N), np.nan)
for t in range(T):
    lo = max(0, t - W + 1)
    w = M[lo:t + 1]
    valid = ~np.isnan(w)
    n = valid.sum(axis=0).astype(float)
    cols = np.where(n >= MINOBS)[0]
    if len(cols) == 0:
        continue
    ws = w[:, cols]
    nn = n[cols]
    mean = np.nanmean(ws, axis=0)
    d = ws - mean
    m2 = np.nansum(d ** 2, axis=0) / nn
    m3 = np.nansum(d ** 3, axis=0) / nn
    with np.errstate(divide="ignore", invalid="ignore"):
        g1 = m3 / m2 ** 1.5
        adj = np.sqrt(nn * (nn - 1)) / (nn - 2)
        res = g1 * adj
    res[m2 < 1e-20] = np.nan
    out[t, cols] = res

df["value"] = out[tidx, kidx]
res = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": df["value"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
