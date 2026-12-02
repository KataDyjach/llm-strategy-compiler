import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object).astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.drop_duplicates(["key", "date"], keep="last").reset_index(drop=True)

df["mi"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
mi0 = df["mi"].min()
nm = int(df["mi"].max() - mi0 + 1)
df["mcol"] = (df["mi"] - mi0).astype(int)

codes, uniq = pd.factorize(df["key"])
nb = len(uniq)

cr = df["ret_vw"].to_numpy(np.float64) - df["tret"].to_numpy(np.float64)
cr[~np.isfinite(cr)] = np.nan

W = 36
pad = W - 1
M = np.full((nb, nm + pad), np.nan)
M[codes, df["mcol"].to_numpy() + pad] = cr

value = np.full(len(df), np.nan)
rows_col = df["mcol"].to_numpy()

# process by month in chunks to limit memory
order = np.argsort(rows_col, kind="stable")
for t in range(nm):
    idx = np.where(rows_col == t)[0]
    if len(idx) == 0:
        continue
    b = codes[idx]
    win = M[b, t:t + W]  # columns t..t+35 correspond to months t-35..t
    cnt = np.sum(~np.isnan(win), axis=1)
    cur = win[:, -1]
    s = np.sort(win, axis=1)  # NaN last
    sec = s[:, 1]
    ok = (cnt >= 12) & ~np.isnan(cur)
    value[idx] = np.where(ok, sec, np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": value.astype(np.float64),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
