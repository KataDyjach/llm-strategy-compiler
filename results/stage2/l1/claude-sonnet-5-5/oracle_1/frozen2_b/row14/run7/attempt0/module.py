import pandas as pd
import numpy as np

def norm(s):
    return s.astype(str).str.strip().str.upper()

rt = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
rt["cusip"] = norm(rt["cusip"])
rt["date"] = pd.to_datetime(rt["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
rt = rt.drop_duplicates(["cusip", "date"], keep="first")

mm = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
mm["cusip"] = norm(mm["cusip"])
# first-of-month date stands for that calendar month -> map to that month end
mm["date"] = (pd.to_datetime(mm["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0))
mm = mm.drop_duplicates(["cusip", "date"], keep="first")

df = rt.merge(mm, on=["cusip", "date"], how="left")
df["value"] = (df["mom6_m"].astype("float64") * df["rating"].astype("float64")).astype("float64")
df.loc[~np.isfinite(df["value"]), "value"] = np.nan
out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
