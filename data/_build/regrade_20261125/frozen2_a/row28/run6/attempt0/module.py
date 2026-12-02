import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["mi"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df["x"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df = df.drop_duplicates(["key", "date"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["key"])
df["bi"] = codes
m0 = int(df["mi"].min())
m1 = int(df["mi"].max())
T = m1 - m0 + 1
N = len(uniq)
mat = np.full((N, T), np.nan)
mat[df["bi"].values, (df["mi"] - m0).values] = df["x"].values

W, MINOBS = 36, 12
res = np.full((N, T), np.nan)
for t in range(T):
    lo = max(0, t - W + 1)
    blk = mat[:, lo:t + 1]
    cnt = np.sum(~np.isnan(blk), axis=1)
    ok = cnt >= MINOBS
    if not ok.any():
        continue
    sub = blk[ok]
    if sub.shape[1] < 2:
        continue
    part = np.partition(sub, 1, axis=1)  # NaNs sort last
    res[ok, t] = part[:, 1]

df["value"] = res[df["bi"].values, (df["mi"] - m0).values].astype("float64")
out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
