import pandas as pd
import numpy as np
import os

def norm(s):
    return s.astype(str).str.strip().str.upper()

# Panel keys (defines the output universe)
p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
p["cusip"] = p["cusip"].astype(object).astype(str)
p["key"] = norm(p["cusip"])
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p = p.drop_duplicates(["key", "date"])

# Momentum: first-of-month date -> calendar month end
m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["key"] = norm(m["cusip"].astype(object))
m["date"] = pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
m["mom6_m"] = m["mom6_m"].astype("float64")
m = m.drop_duplicates(["key", "date"])[["key", "date", "mom6_m"]]

# Rating
r = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
r["key"] = norm(r["cusip"].astype(object))
r["date"] = pd.to_datetime(r["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
r = r.drop_duplicates(["key", "date"])[["key", "date", "rating"]]

df = p.merge(m, on=["key", "date"], how="left").merge(r, on=["key", "date"], how="left")
df["value"] = (df["mom6_m"].astype("float64") * df["rating"].astype("float64")).astype("float64")
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
