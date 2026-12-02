import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).where(df["cusip"].notna(), None)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
m0, m1 = int(df["m"].min()), int(df["m"].max())
nm = m1 - m0 + 1
codes, uniques = pd.factorize(df["cusip"])
nb = len(uniques)
mi = (df["m"].values - m0).astype(int)

W = 24
MINOBS = 12
# pad W-1 empty months in front so windows are always full width
mat = np.full((nb, nm + W - 1), np.nan)
mat[codes, mi + W - 1] = df["ret_vw"].values

vol = np.full((nb, nm), np.nan)
for t in range(nm):
    win = mat[:, t:t + W]
    ok = ~np.isnan(win)
    n = ok.sum(axis=1)
    s = np.where(ok, win, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        dev = np.where(ok, win - mean[:, None], 0.0)
        var = (dev ** 2).sum(axis=1) / (n - 1)
    v = np.sqrt(var)
    valid = (n >= MINOBS) & ok[:, -1]
    vol[:, t] = np.where(valid, v, np.nan)

df["value"] = vol[codes, mi]
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
