import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df[np.isfinite(df["ret_vw"].to_numpy())]
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df = df.drop_duplicates(["cusip", "m"], keep="last")

codes, uniq = pd.factorize(df["cusip"])
mmin, mmax = int(df["m"].min()), int(df["m"].max())
T = mmax - mmin + 1
N = len(uniq)
mi = df["m"].to_numpy() - mmin
M = np.full((T, N), np.nan)
M[mi, codes] = df["ret_vw"].to_numpy()

W, MINOBS = 60, 12
S = np.full((T, N), np.nan)
for t in range(T):
    cur = M[t]
    obs_now = np.isfinite(cur)
    if not obs_now.any():
        continue
    idx = np.where(obs_now)[0]
    win = M[max(0, t - W + 1):t + 1][:, idx]
    ok = np.isfinite(win)
    n = ok.sum(axis=0)
    w0 = np.where(ok, win, 0.0)
    mean = w0.sum(axis=0) / np.maximum(n, 1)
    c = np.where(ok, win - mean, 0.0)
    m2 = (c ** 2).sum(axis=0) / np.maximum(n, 1)
    m3 = (c ** 3).sum(axis=0) / np.maximum(n, 1)
    msq = (w0 ** 2).sum(axis=0) / np.maximum(n, 1)
    valid = (n >= MINOBS) & (m2 > 0) & (m2 > 1e-12 * msq)
    with np.errstate(divide="ignore", invalid="ignore"):
        sk = m3 / m2 ** 1.5
    sk[~valid] = np.nan
    S[t, idx] = sk

vals = S[mi, codes]
out = pd.DataFrame({
    "cusip": df["cusip"].to_numpy(),
    "date": df["date"].to_numpy(),
    "value": vals.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
