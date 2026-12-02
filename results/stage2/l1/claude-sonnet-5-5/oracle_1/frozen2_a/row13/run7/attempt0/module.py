import pandas as pd, numpy as np

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ff17num"])
p["cusip"] = p["cusip"].astype(str)
p["key"] = p["cusip"].str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ff17num"] = p["ff17num"].astype(float)
p = p.drop_duplicates(["key", "date"], keep="last")

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["key"] = m["cusip"].astype(str).str.strip().str.upper()
m["date"] = (pd.to_datetime(m["date"]) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
m["mom6_m"] = m["mom6_m"].astype("float64")
m = m.drop_duplicates(["key", "date"], keep="last")[["key", "date", "mom6_m"]]

d = p.merge(m, on=["key", "date"], how="left")
d.loc[~d["ff17num"].between(1, 17), "ff17num"] = np.nan
avg = d.groupby(["date", "ff17num"])["mom6_m"].transform("mean")
d["value"] = (d["mom6_m"] - avg).astype("float64")
d.loc[d["ff17num"].isna(), "value"] = np.nan

out = d[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
