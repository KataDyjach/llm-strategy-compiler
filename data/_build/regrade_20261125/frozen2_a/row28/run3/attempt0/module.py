import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ex"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last")

# month index
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1
codes, uniq = pd.factorize(df["cusip"])
n = len(uniq)
mat = np.full((n, nm), np.nan)
mi = df["m"].values - mmin
mat[codes, mi] = df["ex"].values  # NaN stays NaN

W, MINOBS = 36, 12
res = np.full((n, nm), np.nan)
for t in range(nm):
    lo = max(0, t - W + 1)
    win = mat[:, lo:t + 1]
    cnt = np.sum(~np.isnan(win), axis=1)
    ok = cnt >= MINOBS
    if not ok.any():
        continue
    idx = np.where(ok)[0]
    srt = np.sort(win[idx], axis=1)  # NaN sorted last
    res[idx, t] = srt[:, 1]

df["value"] = res[codes, mi]
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out = out.reset_index(drop=True)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
