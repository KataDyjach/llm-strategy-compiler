import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["mi"] = df["date"].dt.year * 12 + df["date"].dt.month
df["ex"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["cusip"])
mi = df["mi"].to_numpy()
m0, m1 = mi.min(), mi.max()
W = 36
T = m1 - m0 + 1
# pad W-1 months before the first month
nb = len(uniq)
ex = df["ex"].to_numpy()
col = (mi - m0) + (W - 1)

res = np.full(len(df), np.nan)
CH = 2000
order = np.argsort(codes, kind="stable")
sc = codes[order]
bounds = np.searchsorted(sc, np.arange(0, nb + CH, CH))
for ci in range(len(bounds) - 1):
    lo, hi = bounds[ci], bounds[min(ci + 1, len(bounds) - 1)]
    if hi <= lo:
        continue
    idx = order[lo:hi]
    b0 = ci * CH
    nrows = min(CH, nb - b0)
    M = np.full((nrows, T + W - 1), np.inf)
    vals = ex[idx]
    ok = np.isfinite(vals)
    M[codes[idx] - b0, col[idx]] = np.where(ok, vals, np.inf)
    win = sliding_window_view(M, W, axis=1)  # nrows x T x W
    cnt = np.isfinite(win).sum(axis=2)
    part = np.partition(win, 1, axis=2)[:, :, 1]
    out = np.where(cnt >= 12, part, np.nan)
    res[idx] = out[codes[idx] - b0, mi[idx] - m0]

out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"],
                    "value": res.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
