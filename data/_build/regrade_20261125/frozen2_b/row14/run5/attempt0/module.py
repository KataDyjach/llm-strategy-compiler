import pandas as pd, numpy as np

def norm(s):
    return s.astype(str).str.strip().str.upper()

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
p["cusip"] = norm(p["cusip"])
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p = p.drop_duplicates(["cusip", "date"])

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = norm(m["cusip"])
m["date"] = (pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0))
m["mom6_m"] = m["mom6_m"].astype("float64")
m = m.drop_duplicates(["cusip", "date"], keep="last")

r = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
r["cusip"] = norm(r["cusip"])
r["date"] = pd.to_datetime(r["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
r["rating"] = r["rating"].astype("float64")
r = r.drop_duplicates(["cusip", "date"], keep="last")

d = p.merge(m, on=["cusip", "date"], how="left").merge(r, on=["cusip", "date"], how="left")
d["value"] = (d["mom6_m"] * d["rating"]).astype("float64")
d = d[["cusip", "date", "value"]]
d["cusip"] = d["cusip"].astype(str)

import os
os.makedirs("/output", exist_ok=True)
d.to_parquet("/output/result.parquet", index=False)
