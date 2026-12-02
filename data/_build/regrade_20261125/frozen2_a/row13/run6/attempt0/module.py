import pandas as pd
import numpy as np
import os

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p = p.drop_duplicates(["cusip", "date"])

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
# first-of-month date stands for that calendar month -> month end
m["date"] = (pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0))
m["mom6_m"] = m["mom6_m"].astype("float64")
m = m.drop_duplicates(["cusip", "date"])

d = m.merge(p, on=["cusip", "date"], how="left")
d["ind"] = d["ff17num"]
grp = d.groupby(["date", "ind"])["mom6_m"].transform("mean")
d["value"] = np.where(d["ind"].notna(), d["mom6_m"] - grp, np.nan).astype("float64")

out = d[["cusip", "date", "value"]].copy()
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
