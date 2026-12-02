import pandas as pd
import numpy as np
import os

rt = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
rt["cusip"] = rt["cusip"].astype(object).astype(str).str.strip().str.upper()
rt["date"] = pd.to_datetime(rt["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
rt["date"] = rt["date"].astype("datetime64[ns]")
rt["rating"] = rt["rating"].astype("float64")
rt = rt.drop_duplicates(["cusip", "date"], keep="last")

mm = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
mm["cusip"] = mm["cusip"].astype(object).astype(str).str.strip().str.upper()
# first-of-month date stands for that calendar month -> month end
mm["date"] = (pd.to_datetime(mm["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
mm["mom6_m"] = mm["mom6_m"].astype("float64")
mm = mm.drop_duplicates(["cusip", "date"], keep="last")

df = rt.merge(mm, on=["cusip", "date"], how="left")
df["value"] = (df["mom6_m"] * df["rating"]).astype("float64")
out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
