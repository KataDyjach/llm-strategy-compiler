import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).values.astype("datetime64[ns]")
df["date"] = pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)
df["ret_vw"] = df["ret_vw"].astype("float64")

df = df.drop_duplicates(["key", "date"], keep="last").reset_index(drop=True)

months = pd.date_range(df["date"].min(), df["date"].max(), freq="M")
midx = pd.Index(months)
mi = midx.get_indexer(df["date"])
keys, ki = np.unique(df["key"].values, return_inverse=True)

T, N = len(months), len(keys)
R = np.full((T, N), np.nan)
R[mi, ki] = df["ret_vw"].values

W, MINN = 60, 12
S = np.full((T, N), np.nan)
for t in range(T):
    lo = max(0, t - W + 1)
    w = R[lo:t + 1]
    ok = ~np.isnan(w)
    n = ok.sum(axis=0).astype(float)
    cnt = np.where(n > 0, n, np.nan)
    mean = np.nansum(w, axis=0) / cnt
    d = np.where(ok, w - mean, 0.0)
    m2 = (d ** 2).sum(axis=0)
    m3 = (d ** 3).sum(axis=0)
    with np.errstate(all="ignore"):
        s = np.sqrt(m2 / (n - 1))
        sk = n / ((n - 1) * (n - 2)) * m3 / s ** 3
    sk = np.where((n >= MINN) & (s > 1e-12), sk, np.nan)
    S[t] = sk

df["value"] = S[mi, ki]
out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
    "value": df["value"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
