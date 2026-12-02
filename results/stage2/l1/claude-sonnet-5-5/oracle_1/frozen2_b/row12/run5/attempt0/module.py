import pandas as pd
import numpy as np
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df = df.drop(columns="ret_vw")
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month

# one row per bond-month, preferring an observed return
df["obs"] = df["ret"].notna()
df = df.sort_values(["cusip", "m", "obs"]).drop_duplicates(["cusip", "m"], keep="last")
df = df.drop(columns="obs").reset_index(drop=True)

base = df[["cusip", "m", "date", "ret"]].copy()
base = base.rename(columns={"ret": "ret_t"})
total = np.zeros(len(base))
ok = base["ret_t"].notna().values

lookup = df[["cusip", "m", "ret"]]
for k in range(1, 6):
    sh = lookup.copy()
    sh["m"] = sh["m"] + k  # return of month t-k aligned to month t
    sh = sh.rename(columns={"ret": f"r{k}"})
    base = base.merge(sh, on=["cusip", "m"], how="left")
    v = base[f"r{k}"]
    ok &= v.notna().values
    total = total + v.fillna(0).values

base["value"] = np.where(ok, total, np.nan)
out = base[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["cusip"] = out["cusip"].astype(str)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
