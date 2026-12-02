import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)
df.loc[~np.isfinite(df["ret_vw"].values), "ret_vw"] = np.nan

df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
m0 = int(df["m"].min())
nm = int(df["m"].max()) - m0 + 1
codes, uniq = pd.factorize(df["cusip"])
nb = len(uniq)
mi = (df["m"].values - m0).astype(int)

W = np.full((nm, nb), np.nan)
W[mi, codes] = df["ret_vw"].values

W_val = np.full(len(df), np.nan)
res = np.full((nm, nb), np.nan)
for t in range(nm):
    lo = max(0, t - 23)
    blk = W[lo:t + 1]
    obs = ~np.isnan(blk)
    n = obs.sum(axis=0)
    s = np.where(obs, blk, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        dev = np.where(obs, blk - mean, 0.0)
        ss = (dev ** 2).sum(axis=0)
        sd = np.sqrt(ss / (n - 1))
    ok = (n >= 12) & obs[-1]
    res[t] = np.where(ok, sd, np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values,
    "value": res[mi, codes].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
