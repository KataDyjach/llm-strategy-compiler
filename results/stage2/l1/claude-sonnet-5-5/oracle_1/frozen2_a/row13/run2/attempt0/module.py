import os
import numpy as np
import pandas as pd

# Panel: industry code per bond-month (month-end dates)
p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p = p.drop_duplicates(["cusip", "date"], keep="last")

# Supplied momentum: first-of-month dates -> calendar month end
m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(object).astype(str).str.strip().str.upper()
m["date"] = pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
m["mom6_m"] = m["mom6_m"].astype("float64")
m = m.drop_duplicates(["cusip", "date"], keep="last")

df = m.merge(p, on=["cusip", "date"], how="left")

# Industry average of supplied momentum per month (equal-weighted, non-missing only)
valid = df["mom6_m"].notna() & df["ff17num"].notna()
g = df.loc[valid].groupby(["date", "ff17num"])["mom6_m"].transform("mean")
ind_mean = pd.Series(np.nan, index=df.index)
ind_mean.loc[valid] = g
df["value"] = (df["mom6_m"] - ind_mean).astype("float64")

out = df[["cusip", "date", "value"]].copy()
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
