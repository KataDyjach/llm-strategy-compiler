import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df = df.drop(columns="ret_vw")
df = df[df["ret"].notna() & np.isfinite(df["ret"])]
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df = df.drop_duplicates(["cusip", "m"], keep="last")

m0 = int(df["m"].min())
nm = int(df["m"].max()) - m0 + 1
codes, uniq = pd.factorize(df["cusip"])
nb = len(uniq)
mi = (df["m"].values - m0).astype(np.int64)

M = np.full((nm, nb), np.nan)
M[mi, codes] = df["ret"].values

W = 60
MINOBS = 12
out = np.full((nm, nb), np.nan)
for t in range(nm):
    cols = np.where(~np.isnan(M[t]))[0]
    if len(cols) == 0:
        continue
    lo = max(0, t - W + 1)
    blk = M[lo:t + 1][:, cols]
    obs = ~np.isnan(blk)
    n = obs.sum(axis=0)
    s = np.where(obs, blk, 0.0).sum(axis=0)
    mean = s / np.maximum(n, 1)
    c = np.where(obs, blk - mean, 0.0)
    m2 = (c ** 2).sum(axis=0) / np.maximum(n, 1)
    m3 = (c ** 3).sum(axis=0) / np.maximum(n, 1)
    ms = (np.where(obs, blk, 0.0) ** 2).sum(axis=0) / np.maximum(n, 1)
    ok = (n >= MINOBS) & (m2 > 1e-12 * ms) & (m2 > 1e-24)
    res = np.full(len(cols), np.nan)
    res[ok] = m3[ok] / m2[ok] ** 1.5
    out[t, cols] = res

# results for observed bond-months
vals = out[mi, codes]
res = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
