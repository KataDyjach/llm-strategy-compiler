import pandas as pd
import numpy as np

# Ratings file: the key set, with calendar month-end dates
r = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
r["cusip"] = r["cusip"].astype(str).str.strip().str.upper()
r["date"] = pd.to_datetime(r["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
r = r.drop_duplicates(["cusip", "date"], keep="last")

# Momentum file: the date is the first of the month and stands for that calendar month
m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
m["date"] = pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
m = m.drop_duplicates(["cusip", "date"], keep="last")

df = r.merge(m, on=["cusip", "date"], how="left")
df["value"] = (df["mom6_m"].astype("float64") * df["rating"].astype("float64"))
df["value"] = df["value"].replace([np.inf, -np.inf], np.nan)

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
