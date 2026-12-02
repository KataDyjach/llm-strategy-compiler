import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

df["cr"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")

# calendar month index
mper = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
mmin = int(mper.min())
mi = (mper - mmin).to_numpy()
nm = int(mi.max()) + 1

codes, uniq = pd.factorize(df["cusip"])
nb = len(uniq)

M = np.full((nb, nm), np.nan)
M[codes, mi] = df["cr"].to_numpy()

W = 36
MINOBS = 12
out = np.full(len(df), np.nan)

# compute per month column
res = np.full((nb, nm), np.nan)
for t in range(nm):
    lo = max(0, t - W + 1)
    cur = M[:, t]
    rows = np.where(~np.isnan(cur))[0]
    if len(rows) == 0:
        continue
    win = M[rows, lo:t + 1]
    cnt = (~np.isnan(win)).sum(axis=1)
    s = np.sort(win, axis=1)  # NaN last
    if s.shape[1] >= 2:
        v = s[:, 1]
    else:
        v = np.full(len(rows), np.nan)
    v = np.where(cnt >= MINOBS, v, np.nan)
    res[rows, t] = v

out = res[codes, mi]
result = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"],
    "value": out.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
result.to_parquet("/output/result.parquet", index=False)
