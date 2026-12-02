import pandas as pd
import numpy as np

# Panel: keys, face value and the dated FF17 industry
p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "fce_val", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p["fce"] = p["fce_val"].astype("float64")
p["ind"] = p["ff17num"].astype("float64")
p = p[["cusip", "date", "fce", "ind"]].drop_duplicates(["cusip", "date"])

# Supplied momentum: first-of-month dates become month ends
m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(object).astype(str).str.strip().str.upper()
m["date"] = (pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0))
m["mom"] = m["mom6_m"].astype("float64")
m = m[["cusip", "date", "mom"]].drop_duplicates(["cusip", "date"])

# Left-merge onto the panel so every panel bond-month gets a row
df = p.merge(m, on=["cusip", "date"], how="left")

ok = df["mom"].notna() & df["ind"].notna() & df["fce"].notna()
df["w"] = np.where(ok, np.maximum(df["fce"], 0.0) + 1e-12, 0.0)
df["wm"] = np.where(ok, df["w"] * df["mom"], 0.0)
df["ind_f"] = df["ind"].fillna(-1)

g = df.groupby(["date", "ind_f"])
sw = g["w"].transform("sum")
swm = g["wm"].transform("sum")
mean = swm / sw
val = df["mom"] - mean
val[~ok] = np.nan
df["value"] = val.astype("float64")

out = df[["cusip", "date", "value"]].copy()
out["date"] = out["date"].astype("datetime64[ns]")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
