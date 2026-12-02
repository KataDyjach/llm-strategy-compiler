import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["per"] = df["date"].dt.to_period("M")
df["x"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df.loc[~np.isfinite(df["x"]), "x"] = np.nan

# one row per bond-month
df = df.drop_duplicates(["key", "per"], keep="last").reset_index(drop=True)

keys, kidx = np.unique(df["key"].values, return_inverse=True)
p0 = df["per"].min().ordinal
p1 = df["per"].max().ordinal
T = p1 - p0 + 1
tidx = df["per"].map(lambda p: p.ordinal).values - p0 if False else (df["per"].astype("int64").values - p0)

N = len(keys)
M = np.full((T, N), np.nan)
M[tidx, kidx] = df["x"].values

W = 36
MINOBS = 12
res = np.full((T, N), np.nan)
for t in range(T):
    lo = max(0, t - W + 1)
    win = M[lo:t + 1]
    cnt = np.sum(~np.isnan(win), axis=0)
    if win.shape[0] < 2:
        continue
    s = np.sort(win, axis=0)  # NaN sorted last
    second = s[1]
    ok = cnt >= MINOBS
    res[t, ok] = second[ok]

df["value"] = res[tidx, kidx].astype("float64")
out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
