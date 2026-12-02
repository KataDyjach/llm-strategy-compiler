import pandas as pd
import numpy as np
import os

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
r = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])

m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
r["cusip"] = r["cusip"].astype(str).str.strip().str.upper()

# bring both to month-end, datetime64[ns]
m["date"] = (pd.to_datetime(m["date"]).dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
r["date"] = (pd.to_datetime(r["date"]).dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")

m = m.drop_duplicates(["cusip", "date"], keep="last")
r = r.drop_duplicates(["cusip", "date"], keep="last")

d = r.merge(m, on=["cusip", "date"], how="left")
d["value"] = (d["mom6_m"].astype("float64") * d["rating"].astype("float64")).astype("float64")
d = d[["cusip", "date", "value"]]
d["value"] = d["value"].replace([np.inf, -np.inf], np.nan)

os.makedirs("/output", exist_ok=True)
d.to_parquet("/output/result.parquet", index=False)
