import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).map(lambda x: str(x).strip().upper() if x is not None else None)
df = df[df["cusip"].notna()].copy()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1

# one value per bond-month: keep last observed
df = df.sort_values(["cusip", "m"])
df = df.drop_duplicates(["cusip", "m"], keep="last")

codes, uniq = pd.factorize(df["cusip"])
m0 = df["m"].min()
mi = (df["m"] - m0).values.astype(int)
T = mi.max() + 1
N = len(uniq)
grid = np.full((N, T), np.nan)
grid[codes, mi] = df["ret"].values

W = 24
pad = np.full((N, W - 1), np.nan)
g = np.concatenate([pad, grid], axis=1)  # column j+W-1 corresponds to month j
S = np.zeros((N, T))
C = np.zeros((N, T))
for k in range(W):
    sl = g[:, k:k + T]
    ok = ~np.isnan(sl)
    S += np.where(ok, sl, 0.0)
    C += ok
with np.errstate(invalid="ignore", divide="ignore"):
    mean = S / C
Q = np.zeros((N, T))
for k in range(W):
    sl = g[:, k:k + T]
    ok = ~np.isnan(sl)
    d = np.where(ok, sl - mean, 0.0)
    Q += d * d
with np.errstate(invalid="ignore", divide="ignore"):
    sd = np.sqrt(Q / (C - 1))
valid = (C >= 12) & ~np.isnan(grid)
sd = np.where(valid, sd, np.nan)

val = sd[codes, mi]
out = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
