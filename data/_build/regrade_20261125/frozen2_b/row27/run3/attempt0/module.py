import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip_raw"] = df["cusip"].astype(object).astype(str)
df = df.drop(columns=["cusip"])
df["key"] = df["cusip_raw"].str.strip().str.upper()
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"].to_numpy()), "ret_vw"] = np.nan
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)

# one row per bond-month (keep last)
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["key"])
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1
W = 24
nb = len(uniq)
mat = np.full((nb, nm + W - 1), np.nan)
col = df["m"].to_numpy() - mmin + (W - 1)
mat[codes, col] = df["ret_vw"].to_numpy()

out = np.full((nb, nm), np.nan)
for j in range(nm):
    win = mat[:, j:j + W]
    obs = ~np.isnan(win)
    n = obs.sum(axis=1)
    s = np.where(obs, win, 0.0).sum(axis=1)
    mean = np.where(n > 0, s / np.maximum(n, 1), 0.0)
    dev = np.where(obs, win - mean[:, None], 0.0)
    ss = (dev ** 2).sum(axis=1)
    sd = np.sqrt(ss / np.maximum(n - 1, 1))
    ok = (n >= 12) & obs[:, W - 1]
    out[:, j] = np.where(ok, sd, np.nan)

vals = out[codes, df["m"].to_numpy() - mmin]
# map back to original input cusip string
res = pd.DataFrame({
    "cusip": df["cusip_raw"].astype(str).to_numpy(),
    "date": df["date"].to_numpy(),
    "value": vals.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
