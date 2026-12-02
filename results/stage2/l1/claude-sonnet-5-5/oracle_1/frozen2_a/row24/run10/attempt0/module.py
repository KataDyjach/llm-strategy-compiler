import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# calendar month index
per = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
m0 = int(per.min())
T = int(per.max()) - m0 + 1
df["t"] = (per - m0).astype(int)

codes, uniq = pd.factorize(df["cusip"])
df["c"] = codes
N = len(uniq)

W = 60
MINOBS = 12
out = np.full(len(df), np.nan)

CH = 5000
for s in range(0, N, CH):
    e = min(N, s + CH)
    sel = np.where((codes >= s) & (codes < e))[0]
    sub = df.iloc[sel]
    n_c = e - s
    X = np.full((T + W - 1, n_c), np.nan)  # padded at the front
    X[sub["t"].values + W - 1, sub["c"].values - s] = sub["ret_vw"].values
    # window for month t covers padded rows t .. t+W-1
    cnt = np.zeros((T, n_c))
    s1 = np.zeros((T, n_c))
    for k in range(W):
        blk = X[k:k + T]
        ok = ~np.isnan(blk)
        cnt += ok
        s1 += np.where(ok, blk, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / cnt
    s2 = np.zeros((T, n_c))
    s3 = np.zeros((T, n_c))
    for k in range(W):
        blk = X[k:k + T]
        d = blk - mean
        d = np.where(np.isnan(blk), 0.0, d)
        d2 = d * d
        s2 += d2
        s3 += d2 * d
    with np.errstate(invalid="ignore", divide="ignore"):
        m2 = s2 / cnt
        m3 = s3 / cnt
        g1 = m3 / m2 ** 1.5
        adj = np.sqrt(cnt * (cnt - 1.0)) / (cnt - 2.0)
        sk = g1 * adj
    sk[(cnt < MINOBS) | (m2 < 1e-14)] = np.nan
    sk[~np.isfinite(sk)] = np.nan
    out[sel] = sk[sub["t"].values, sub["c"].values - s]

res = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"],
    "value": out.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
