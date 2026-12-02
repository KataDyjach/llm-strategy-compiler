import pandas as pd, numpy as np

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p = p.drop_duplicates(["cusip", "date"])

m = pd.read_parquet("/inputs/supplied_mom6.parquet")
m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
# first-of-month date stands for that calendar month -> month end
m["date"] = (pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0))
m = m.drop_duplicates(["cusip", "date"])

d = m.merge(p, on=["cusip", "date"], how="left")
d["mom6_m"] = d["mom6_m"].astype("float64")
g = d.groupby(["date", "ff17num"])["mom6_m"].transform("mean")
d["value"] = (d["mom6_m"] - g).astype("float64")
d.loc[d["ff17num"].isna(), "value"] = np.nan

out = d[["cusip", "date", "value"]].copy()
out["date"] = out["date"].astype("datetime64[ns]")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
