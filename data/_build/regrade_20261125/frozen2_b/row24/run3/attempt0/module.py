import os
import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan

# month index (calendar months)
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
df = df.drop_duplicates(["cusip", "m"], keep="last")

codes, uniq = pd.factorize(df["cusip"])
df["b"] = codes
mmin, mmax = int(df["m"].min()), int(df["m"].max())
T = mmax - mmin + 1
nb = len(uniq)
mat = np.full((nb, T), np.nan)
ti = (df["m"].values - mmin).astype(int)
mat[df["b"].values, ti] = df["ret"].values

W, MINOBS = 60, 12
skew = np.full((nb, T), np.nan)
for t in range(T):
    lo = max(0, t - W + 1)
    x = mat[:, lo:t + 1]
    obs = np.isfinite(x)
    n = obs.sum(axis=1)
    ok = obs[:, -1] & (n >= MINOBS)
    if not ok.any():
        continue
    xs = x[ok]
    o = obs[ok]
    nn = n[ok].astype(float)
    mean = np.where(o, xs, 0.0).sum(axis=1) / nn
    c = np.where(o, xs - mean[:, None], 0.0)
    m2 = (c ** 2).sum(axis=1) / nn
    m3 = (c ** 3).sum(axis=1) / nn
    good = m2 > 1e-16 * (1.0 + mean ** 2) * 1e-4
    val = np.full(len(m2), np.nan)
    val[good] = m3[good] / m2[good] ** 1.5
    skew[np.where(ok)[0], t] = val

df["value"] = skew[df["b"].values, (df["m"].values - mmin).astype(int)]
df.loc[df["ret"].isna(), "value"] = np.nan
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
