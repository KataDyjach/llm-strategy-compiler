import pandas as pd
import numpy as np
import os

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ff17num"])
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p = p.drop_duplicates(["cusip", "date"])

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(m["date"]).astype("datetime64[ns]")
m["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
m["mom6_m"] = m["mom6_m"].astype("float64")
m = m.drop_duplicates(["cusip", "date"])

df = p.merge(m, on=["cusip", "date"], how="left")
df["ind"] = df["ff17num"]
valid = df["ind"].notna() & df["mom6_m"].notna()
tmp = df[valid]
avg = tmp.groupby(["date", "ind"])["mom6_m"].transform("mean")
df["value"] = np.nan
df.loc[valid, "value"] = tmp["mom6_m"] - avg
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
