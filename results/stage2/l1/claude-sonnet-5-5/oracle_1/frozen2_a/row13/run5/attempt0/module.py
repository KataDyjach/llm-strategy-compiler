import os
import numpy as np
import pandas as pd

# Panel: keys and industry code
p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p = p.drop_duplicates(["cusip", "date"])

# Supplied momentum: dates are first of month -> month end
m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(object).astype(str).str.strip().str.upper()
m["date"] = pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
m["mom6_m"] = m["mom6_m"].astype("float64")
m = m.drop_duplicates(["cusip", "date"])

d = m.merge(p, on=["cusip", "date"], how="left")

# Industry (FF17) average of supplied momentum per month, requiring at least 2 bonds
valid = d["mom6_m"].notna() & d["ff17num"].notna()
g = d[valid].groupby(["date", "ff17num"])["mom6_m"].agg(["sum", "count"]).reset_index()
g["ind_avg"] = g["sum"] / g["count"]
g.loc[g["count"] < 2, "ind_avg"] = np.nan
d = d.merge(g[["date", "ff17num", "ind_avg"]], on=["date", "ff17num"], how="left")

d["value"] = (d["mom6_m"] - d["ind_avg"]).astype("float64")
d.loc[d["ff17num"].isna(), "value"] = np.nan

out = d[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
