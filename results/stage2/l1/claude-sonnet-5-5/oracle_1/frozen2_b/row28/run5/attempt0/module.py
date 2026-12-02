import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip_raw"] = df["cusip"].astype(object).astype(str)
df["key"] = df["cusip_raw"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
# calendar month index
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
df["x"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["key"])
df["ci"] = codes
m0 = int(df["m"].min())
m1 = int(df["m"].max())
T = m1 - m0 + 1
N = len(uniq)
mat = np.full((N, T), np.nan)
mat[df["ci"].values, (df["m"] - m0).values] = df["x"].values

W, MINOBS = 36, 12
res = np.full((N, T), np.nan)
for t in range(T):
    lo = max(0, t - W + 1)
    win = mat[:, lo:t + 1]
    cnt = (~np.isnan(win)).sum(axis=1)
    ok = (cnt >= MINOBS) & ~np.isnan(mat[:, t])
    idx = np.where(ok)[0]
    if len(idx) == 0:
        continue
    sub = win[idx]  # NaNs sort to the end
    part = np.partition(sub, 1, axis=1)
    res[idx, t] = part[:, 1]

df["value"] = res[df["ci"].values, (df["m"] - m0).values].astype("float64")
out = pd.DataFrame({
    "cusip": df["cusip_raw"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": df["value"],
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
