import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["key", "date"], keep="last").reset_index(drop=True)

df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
mmin, mmax = int(df["m"].min()), int(df["m"].max())
T = mmax - mmin + 1
codes, uniq = pd.factorize(df["key"])
B = len(uniq)
ti = (df["m"].values - mmin).astype(np.int64)

# matrix bond x month
X = np.full((B, T), np.nan)
X[codes, ti] = df["ret_vw"].values
valid = np.isfinite(X)
# center by bond mean for numerical stability
cnt_b = valid.sum(1)
mu_b = np.where(cnt_b > 0, np.nansum(np.where(valid, X, 0.0), 1) / np.maximum(cnt_b, 1), 0.0)
Xc = np.where(valid, X - mu_b[:, None], 0.0)
del X

W = 60
N = np.zeros((B, T))
S1 = np.zeros((B, T))
S2 = np.zeros((B, T))
S3 = np.zeros((B, T))
V = valid.astype(np.float64)
X2 = Xc * Xc
X3 = X2 * Xc
for k in range(W):
    if k == 0:
        N += V; S1 += Xc; S2 += X2; S3 += X3
    else:
        N[:, k:] += V[:, :-k]
        S1[:, k:] += Xc[:, :-k]
        S2[:, k:] += X2[:, :-k]
        S3[:, k:] += X3[:, :-k]
del X2, X3, V, Xc

with np.errstate(invalid="ignore", divide="ignore"):
    n = N
    mean = S1 / n
    m2 = S2 / n - mean ** 2
    m3 = S3 / n - 3 * mean * S2 / n + 2 * mean ** 3
    g1 = m3 / np.power(m2, 1.5)
    adj = np.sqrt(n * (n - 1)) / (n - 2)
    G = g1 * adj
    G[(n < 12) | (m2 <= 1e-14)] = np.nan

df["value"] = G[codes, ti]
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["value"] = out["value"].replace([np.inf, -np.inf], np.nan)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
