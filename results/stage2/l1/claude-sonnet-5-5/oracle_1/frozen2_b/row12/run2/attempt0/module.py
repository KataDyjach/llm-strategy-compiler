import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1

# one row per bond-month: keep the last row with an observed return if duplicates
df = df.sort_values(["cusip", "m", "ret"], na_position="first")
df = df.drop_duplicates(["cusip", "m"], keep="last")
df = df[["cusip", "date", "m", "ret"]].reset_index(drop=True)

base = df[["cusip", "m", "ret"]]
cnt = pd.Series(0, index=df.index, dtype="int64")
tot = pd.Series(0.0, index=df.index)
key = pd.MultiIndex.from_arrays([base["cusip"], base["m"]])
lookup = pd.Series(base["ret"].values, index=key)

for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([df["cusip"], df["m"] - k])
    v = lookup.reindex(idx).values
    ok = ~np.isnan(v)
    cnt += ok.astype(int)
    tot += np.where(ok, v, 0.0)

valid = (cnt == 5) & df["ret"].notna()
df["value"] = np.where(valid, tot, np.nan).astype("float64")

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
