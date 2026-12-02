import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["mi"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df["x"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["cusip"])
df["ci"] = codes
m0 = df["mi"].min()
T = int(df["mi"].max() - m0 + 1)
n = len(uniq)
grid = np.full((n, T), np.nan)
ti = (df["mi"].values - m0).astype(int)
vals = df["x"].values
vals = np.where(np.isfinite(vals), vals, np.nan)
grid[df["ci"].values, ti] = vals

W = 36
res = np.full((n, T), np.nan)
for t in range(T):
    lo = max(0, t - W + 1)
    win = grid[:, lo:t + 1]
    cnt = np.sum(~np.isnan(win), axis=1)
    ok = cnt >= 12
    if not ok.any():
        continue
    idx = np.where(ok)[0]
    s = np.sort(win[idx], axis=1)  # NaN last
    res[idx, t] = s[:, 1]

df["value"] = res[df["ci"].values, ti]
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
