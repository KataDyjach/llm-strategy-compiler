import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

W = 36
MINOBS = 12

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip_raw"] = df["cusip"].astype(object)
df = df[df["cusip_raw"].notna()].copy()
df["key"] = df["cusip_raw"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df["tret"] = df["tret"].astype("float64")
df = df.drop(columns=["cusip"])
df = df.drop_duplicates(["key", "date"], keep="last").reset_index(drop=True)

df["exc"] = df["ret_vw"] - df["tret"]
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
mmin, mmax = int(df["m"].min()), int(df["m"].max())
T = mmax - mmin + 1
df["mi"] = df["m"] - mmin

codes, uniques = pd.factorize(df["key"])
N = len(uniques)
df["bi"] = codes

res = np.full(len(df), np.nan)
# process bonds in chunks
order_chunk = 3000
bi = df["bi"].values
mi = df["mi"].values
exc = df["exc"].values
for start in range(0, N, order_chunk):
    end = min(N, start + order_chunk)
    sel = np.where((bi >= start) & (bi < end))[0]
    if len(sel) == 0:
        continue
    n = end - start
    mat = np.full((n, T + W - 1), np.nan)
    mat[bi[sel] - start, mi[sel] + W - 1] = exc[sel]
    win = sliding_window_view(mat, W, axis=1)  # n x T x W
    srt = np.sort(win, axis=2)  # NaN last
    cnt = np.sum(~np.isnan(win), axis=2)
    val = np.where(cnt >= MINOBS, srt[:, :, 1], np.nan)
    res[sel] = val[bi[sel] - start, mi[sel]]

out = pd.DataFrame({
    "cusip": df["cusip_raw"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": res.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
