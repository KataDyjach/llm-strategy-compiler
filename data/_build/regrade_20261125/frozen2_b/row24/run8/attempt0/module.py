import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).dt.to_period("M")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.dropna(subset=["cusip"])
df = df.drop_duplicates(subset=["cusip", "date"], keep="last")

months = pd.period_range(df["date"].min(), df["date"].max(), freq="M")
mi = {m: i for i, m in enumerate(months)}
T = len(months)
codes, uniq = pd.factorize(df["cusip"])
N = len(uniq)
tidx = (df["date"].astype("int64") - months[0].ordinal).to_numpy()

M = np.full((T, N), np.nan)
M[tidx, codes] = df["ret_vw"].to_numpy()
# non-finite returns are treated as missing
M[~np.isfinite(M)] = np.nan

W, MINOBS = 60, 12
out = np.full((T, N), np.nan)
for t in range(T):
    lo = max(0, t - W + 1)
    win = M[lo:t + 1]
    cur = win[-1]
    n = np.sum(~np.isnan(win), axis=0)
    ok = (~np.isnan(cur)) & (n >= MINOBS)
    if not ok.any():
        continue
    w = win[:, ok]
    nn = n[ok].astype(float)
    mu = np.nanmean(w, axis=0)
    c = w - mu
    m2 = np.nansum(c ** 2, axis=0) / nn
    m3 = np.nansum(c ** 3, axis=0) / nn
    scale = np.nansum(w ** 2, axis=0) / nn
    good = m2 > 1e-12 * scale + 1e-300
    sk = np.full(m2.shape, np.nan)
    sk[good] = m3[good] / m2[good] ** 1.5
    out[t, ok] = sk

res = pd.DataFrame({
    "cusip": uniq[codes],
    "date": months[tidx].to_timestamp(how="end").normalize().astype("datetime64[ns]"),
    "value": out[tidx, codes],
})
res["cusip"] = res["cusip"].astype(str)
res["value"] = res["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
