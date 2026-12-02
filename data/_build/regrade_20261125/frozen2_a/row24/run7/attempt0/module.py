import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

# calendar-month index
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
mmin, mmax = int(df["m"].min()), int(df["m"].max())
ncols = mmax - mmin + 1

codes, uniq = pd.factorize(df["cusip"])
nb = len(uniq)
mat = np.full((ncols, nb), np.nan)
r = df["ret_vw"].values
ok = ~np.isnan(r)
mat[df["m"].values[ok] - mmin, codes[ok]] = r[ok]

# demean per bond (skewness is shift-invariant; improves numerical stability)
mu = np.nanmean(np.where(np.isnan(mat), np.nan, mat), axis=0)
mu = np.where(np.isnan(mu), 0.0, mu)
x = mat - mu

X = pd.DataFrame(x)
W, MINP = 60, 12
cnt = X.notna().astype(float).rolling(W, min_periods=1).sum().values
s1 = X.rolling(W, min_periods=1).sum().values
s2 = (X ** 2).rolling(W, min_periods=1).sum().values
s3 = (X ** 3).rolling(W, min_periods=1).sum().values

with np.errstate(divide="ignore", invalid="ignore"):
    n = cnt
    mean = s1 / n
    m2 = s2 / n - mean ** 2
    m3 = s3 / n - 3 * mean * s2 / n + 2 * mean ** 3
    skew = m3 / np.power(m2, 1.5)
valid = (cnt >= MINP) & (m2 > 1e-12)
skew = np.where(valid, skew, np.nan)

rows = df["m"].values - mmin
df["value"] = skew[rows, codes].astype("float64")
out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
