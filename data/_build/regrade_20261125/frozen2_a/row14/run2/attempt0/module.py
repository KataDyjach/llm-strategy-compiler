import pandas as pd
import numpy as np
import os

rt = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
mm = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])

rt["cusip_orig"] = rt["cusip"].astype(str)
rt["key"] = rt["cusip_orig"].str.strip().str.upper()
rt["date"] = pd.to_datetime(rt["date"]).dt.as_unit("ns") + pd.offsets.MonthEnd(0)
rt = rt.drop_duplicates(["key", "date"], keep="last")

mm["key"] = mm["cusip"].astype(str).str.strip().str.upper()
# first-of-month date stands for that calendar month -> month end
mm["date"] = pd.to_datetime(mm["date"]).dt.as_unit("ns") + pd.offsets.MonthEnd(0)
mm = mm.drop_duplicates(["key", "date"], keep="last")[["key", "date", "mom6_m"]]

df = rt.merge(mm, on=["key", "date"], how="left")
df["value"] = df["mom6_m"].astype("float64") * df["rating"].astype("float64")
df["value"] = df["value"].replace([np.inf, -np.inf], np.nan)

out = pd.DataFrame({
    "cusip": df["cusip_orig"].astype(str),
    "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
    "value": df["value"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
