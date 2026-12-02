import pandas as pd
import numpy as np
import os

def norm(s):
    return s.astype(str).str.strip().str.upper()

# rating (month-end dates)
r = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
r["cusip"] = norm(r["cusip"])
r["date"] = pd.to_datetime(r["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
r = r.drop_duplicates(["cusip", "date"], keep="last")

# momentum (first-of-month dates standing for that calendar month -> month end)
m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = norm(m["cusip"])
m["date"] = pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
m = m.drop_duplicates(["cusip", "date"], keep="last")

df = r.merge(m, on=["cusip", "date"], how="left")
df["value"] = (df["mom6_m"].astype("float64") * df["rating"].astype("float64")).astype("float64")
out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")
out.loc[~np.isfinite(out["value"]), "value"] = np.nan

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
