import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

W = 36
MINOBS = 12

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object).astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.drop_duplicates(["key", "date"], keep="last").reset_index(drop=True)

ex = df["ret_vw"].astype("float64").to_numpy() - df["tret"].astype("float64").to_numpy()
ex[~np.isfinite(ex)] = np.nan
df["ex"] = ex

d = df["date"]
mi = (d.dt.year.to_numpy() * 12 + d.dt.month.to_numpy()).astype(np.int64)
m0 = mi.min()
T = int(mi.max() - m0 + 1)
tcol = (mi - m0).astype(np.int64)

codes, uniques = pd.factorize(df["key"])
N = len(uniques)

res = np.full(len(df), np.nan)
CH = 2000
# sort rows by bond code for chunking
order = np.argsort(codes, kind="stable")
sc = codes[order]
bounds = np.searchsorted(sc, np.arange(0, N + CH, CH))
for ci in range(len(bounds) - 1):
    lo, hi = bounds[ci], bounds[ci + 1]
    if lo >= hi:
        continue
    idx = order[lo:hi]
    b0 = ci * CH
    nb = min(CH, N - b0)
    M = np.full((nb, T + W - 1), np.nan)
    r = codes[idx] - b0
    M[r, tcol[idx] + W - 1] = df["ex"].to_numpy()[idx]
    win = sliding_window_view(M, W, axis=1)  # nb, T, W
    cnt = np.sum(~np.isnan(win), axis=2)
    srt = np.sort(win, axis=2)  # NaN at end
    second = srt[:, :, 1]
    cur = M[:, W - 1:]
    ok = (cnt >= MINOBS) & ~np.isnan(cur)
    val = np.where(ok, second, np.nan)
    res[idx] = val[r, tcol[idx]]

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": res.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
