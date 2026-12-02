import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

W = 60
MINOBS = 12

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1

# one row per bond-month (keep last)
df = df.drop_duplicates(["cusip", "m"], keep="last")

codes, uniq = pd.factorize(df["cusip"])
df["b"] = codes
m0 = int(df["m"].min())
T = int(df["m"].max()) - m0 + 1
N = len(uniq)

bi = df["b"].values
ti = (df["m"].values - m0).astype(int)
rv = df["ret_vw"].values

# month-end date per month index
month_idx = np.arange(T) + m0
dates_by_t = pd.to_datetime(
    [f"{i // 12}-{i % 12 + 1:02d}-01" for i in month_idx]
) + pd.offsets.MonthEnd(0)
dates_by_t = np.asarray(dates_by_t.astype("datetime64[ns]"))

out_b, out_t, out_v = [], [], []

CH = 2000
for s in range(0, N, CH):
    e = min(N, s + CH)
    sel = (bi >= s) & (bi < e)
    M = np.full((e - s, T + W - 1), np.nan)
    M[bi[sel] - s, ti[sel] + W - 1] = rv[sel]
    win = sliding_window_view(M, W, axis=1)  # (n, T, W)
    cur = M[:, W - 1:]
    obs = ~np.isnan(win)
    n = obs.sum(axis=2)
    x = np.where(obs, win, 0.0)
    mean = x.sum(axis=2) / np.maximum(n, 1)
    d = np.where(obs, win - mean[:, :, None], 0.0)
    m2 = (d ** 2).sum(axis=2) / np.maximum(n, 1)
    m3 = (d ** 3).sum(axis=2) / np.maximum(n, 1)
    valid = (~np.isnan(cur)) & (n >= MINOBS) & (m2 > 1e-14)
    sk = np.full(m2.shape, np.nan)
    sk[valid] = m3[valid] / m2[valid] ** 1.5
    # output rows where the bond has an observed return in the month
    ii, tt = np.nonzero(~np.isnan(cur))
    out_b.append(ii + s)
    out_t.append(tt)
    out_v.append(sk[ii, tt])

ob = np.concatenate(out_b)
ot = np.concatenate(out_t)
ov = np.concatenate(out_v)

res = pd.DataFrame({
    "cusip": np.asarray(uniq)[ob].astype(str),
    "date": dates_by_t[ot],
    "value": ov.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
