import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ex"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# month index
per = df["date"].dt.to_period("M")
mi = (per.dt.year * 12 + per.dt.month).to_numpy().astype(np.int64)
m0, m1 = mi.min(), mi.max()
T = m1 - m0 + 1
codes, uniq = pd.factorize(df["cusip"])
N = len(uniq)
mat = np.full((T, N), np.nan)
mat[mi - m0, codes] = df["ex"].to_numpy()

W = 36
res = np.full((T, N), np.nan)
for t in range(T):
    lo = max(0, t - W + 1)
    blk = mat[lo:t + 1]
    cnt = np.sum(~np.isnan(blk), axis=0)
    if blk.shape[0] < 2:
        continue
    s = np.sort(blk, axis=0)  # NaNs last
    v = s[1].copy()
    v[cnt < 12] = np.nan
    res[t] = v

df["value"] = res[mi - m0, codes].astype("float64")
out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
