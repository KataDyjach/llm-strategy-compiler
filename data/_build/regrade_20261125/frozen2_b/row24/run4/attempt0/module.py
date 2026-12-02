import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan
df = df.drop(columns=["ret_vw"])
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month

# keep only observed returns; one per bond-month (last)
obs = df[df["ret"].notna()].drop_duplicates(["cusip", "m"], keep="last")
obs = obs.sort_values(["cusip", "m"], kind="mergesort").reset_index(drop=True)

cus = obs["cusip"].to_numpy()
mm = obs["m"].to_numpy(dtype=np.int64)
rr = obs["ret"].to_numpy(dtype=np.float64)
dd = obs["date"].to_numpy()

n = len(obs)
vals = np.full(n, np.nan)

# group boundaries
chg = np.flatnonzero(cus[1:] != cus[:-1]) + 1
starts = np.concatenate([[0], chg])
ends = np.concatenate([chg, [n]])

for s, e in zip(starts, ends):
    if e - s < 12:
        continue
    m = mm[s:e]
    r = rr[s:e]
    lo = np.searchsorted(m, m - 59, side="left")
    for i in range(e - s):
        j0 = lo[i]
        k = i + 1 - j0
        if k < 12:
            continue
        x = r[j0:i + 1]
        c = x - x.mean()
        m2 = np.mean(c * c)
        mx = np.max(np.abs(x))
        if not (m2 > (1e-9 * mx) ** 2) or m2 <= 0:
            continue
        m3 = np.mean(c ** 3)
        vals[s + i] = m3 / m2 ** 1.5

out = pd.DataFrame({"cusip": cus.astype(str), "date": dd, "value": vals})
out["date"] = out["date"].astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
