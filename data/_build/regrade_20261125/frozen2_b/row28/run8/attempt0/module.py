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
df = df.drop_duplicates(["key", "mi"], keep="last")

keys, kidx = np.unique(df["key"].values, return_inverse=True)
m0, m1 = df["mi"].min(), df["mi"].max()
T = m1 - m0 + 1
N = len(keys)
grid = np.full((N, T), np.nan)
ti = (df["mi"].values - m0).astype(int)
grid[kidx, ti] = df["x"].values

W = 36
inf = np.inf
g = np.where(np.isfinite(grid), grid, inf)
min1 = np.full((N, T), inf)
min2 = np.full((N, T), inf)
cnt = np.zeros((N, T), dtype=np.int16)
for s in range(W):
    sh = np.full((N, T), inf)
    if s == 0:
        sh = g.copy()
    else:
        sh[:, s:] = g[:, :T - s]
    cnt += np.isfinite(sh)
    min2 = np.minimum(min2, np.maximum(min1, sh))
    min1 = np.minimum(min1, sh)

valid = np.isfinite(grid) & (cnt >= 12) & np.isfinite(min2)
val = np.where(valid, min2, np.nan)

# output rows for observed bond-months
orig = df.groupby("key")["cusip"].first()
rows_k = kidx
out = pd.DataFrame({
    "cusip": orig.reindex(keys).values[kidx],
    "date": df["date"].values,
    "value": val[kidx, ti].astype("float64"),
})
out["date"] = out["date"].astype("datetime64[ns]")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
