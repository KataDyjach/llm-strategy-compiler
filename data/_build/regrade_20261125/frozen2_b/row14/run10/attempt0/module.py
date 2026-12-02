import pandas as pd
import numpy as np
import os

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
r = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])

def norm(s):
    return s.astype(object).astype(str).str.strip().str.upper()

m["cusip"] = norm(m["cusip"])
r["cusip"] = norm(r["cusip"])

# mom6 date is first of month and stands for that calendar month -> month end
m["date"] = (pd.to_datetime(m["date"]).astype("datetime64[ns]")
             + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
r["date"] = (pd.to_datetime(r["date"]).astype("datetime64[ns]")
             + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")

m = m.drop_duplicates(["cusip", "date"], keep="last")
r = r.drop_duplicates(["cusip", "date"], keep="last")

df = r.merge(m, on=["cusip", "date"], how="left")
val = df["mom6_m"].astype("float64") * df["rating"].astype("float64")
val = val.replace([np.inf, -np.inf], np.nan)
out = pd.DataFrame({"cusip": df["cusip"].astype(str),
                    "date": df["date"].astype("datetime64[ns]"),
                    "value": val.astype("float64")})

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
