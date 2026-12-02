import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
df = df.drop_duplicates(["cusip", "m"], keep="last")

codes, uniq = pd.factorize(df["cusip"])
df["bi"] = codes
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nM = mmax - mmin + 1
nB = len(uniq)
mat = np.full((nB, nM), np.nan)
mi = (df["m"].values - mmin).astype(int)
mat[df["bi"].values, mi] = df["ret"].values

W, MINOBS = 60, 12
bi_arr = df["bi"].values
vals = np.full(len(df), np.nan)
# row positions by month
order = np.argsort(mi, kind="stable")
mi_sorted = mi[order]
starts = np.searchsorted(mi_sorted, np.arange(nM), side="left")
ends = np.searchsorted(mi_sorted, np.arange(nM), side="right")

for t in range(nM):
    rows = order[starts[t]:ends[t]]
    if len(rows) == 0:
        continue
    b = bi_arr[rows]
    lo = max(0, t - W + 1)
    x = mat[b, lo:t + 1]
    obs = np.isfinite(x)
    n = obs.sum(axis=1)
    with np.errstate(all="ignore"):
        xs = np.where(obs, x, 0.0)
        mean = xs.sum(axis=1) / n
        c = np.where(obs, x - mean[:, None], 0.0)
        m2 = (c ** 2).sum(axis=1) / n
        m3 = (c ** 3).sum(axis=1) / n
        sk = m3 / m2 ** 1.5
    ok = (n >= MINOBS) & np.isfinite(x[:, -1]) & (m2 > 1e-14) & np.isfinite(sk)
    sk = np.where(ok, sk, np.nan)
    vals[rows] = sk

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
