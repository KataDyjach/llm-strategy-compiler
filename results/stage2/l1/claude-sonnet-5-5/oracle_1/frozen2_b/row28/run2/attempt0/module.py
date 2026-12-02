import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ex"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# calendar month index
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1
W = 36
codes, uniq = pd.factorize(df["cusip"])
nc = len(uniq)
mi = (df["m"].values - mmin).astype(np.int64)

# padded matrix: W-1 leading NaN columns
M = np.full((nc, nm + W - 1), np.nan)
M[codes, mi + W - 1] = df["ex"].values

values = np.full(len(df), np.nan)
# per-row lookup
order_rows = np.arange(len(df))
chunk = 2000
res = np.full((nc, nm), np.nan)
for s in range(0, nc, chunk):
    e = min(nc, s + chunk)
    sub = M[s:e]
    win = np.lib.stride_tricks.sliding_window_view(sub, W, axis=1)  # (n, nm, W)
    srt = np.sort(win, axis=2)  # NaN sorted last
    cnt = np.sum(~np.isnan(win), axis=2)
    second = srt[:, :, 1]
    cur = sub[:, W - 1:]
    ok = (cnt >= 12) & ~np.isnan(cur)
    res[s:e] = np.where(ok, second, np.nan)

df["value"] = res[codes, mi]
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
