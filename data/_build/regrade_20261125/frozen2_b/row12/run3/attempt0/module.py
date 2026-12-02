import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)

# one row per bond-month, prefer observed return
df = df.sort_values(["cusip", "m", "ret_vw"], na_position="last")
df = df.drop_duplicates(["cusip", "m"], keep="first").reset_index(drop=True)

codes, uniques = pd.factorize(df["cusip"])
df["cid"] = codes
mmin = df["m"].min()
nm = df["m"].max() - mmin + 1
n = len(uniques)

mat = np.full((n, nm), np.nan)
mat[df["cid"].values, (df["m"] - mmin).values] = df["ret_vw"].values

# value at t: sum of t-5..t-1, require all observed and ret at t observed
ci = df["cid"].values
ti = (df["m"] - mmin).values
total = np.zeros(len(df))
ok = ~np.isnan(mat[ci, ti])
for k in range(1, 6):
    idx = ti - k
    valid = idx >= 0
    v = np.full(len(df), np.nan)
    v[valid] = mat[ci[valid], idx[valid]]
    ok &= ~np.isnan(v)
    total += np.nan_to_num(v)
value = np.where(ok, total, np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": value.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
