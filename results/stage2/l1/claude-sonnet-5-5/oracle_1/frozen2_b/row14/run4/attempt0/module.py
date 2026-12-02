import pandas as pd
import numpy as np
import os

def norm(s):
    return s.astype(str).str.strip().str.upper()

# Rating file: keys are calendar month ends
r = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
r["cusip_orig"] = r["cusip"].astype(str)
r["key"] = norm(r["cusip"])
r["date"] = pd.to_datetime(r["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
r = r[["cusip_orig", "key", "date", "rating"]]
r = r.drop_duplicates(["key", "date"], keep="last")

# Momentum file: first-of-month dates stand for that calendar month -> month end
m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["key"] = norm(m["cusip"])
m["date"] = pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
m = m[["key", "date", "mom6_m"]].drop_duplicates(["key", "date"], keep="last")

df = r.merge(m, on=["key", "date"], how="left")
df["value"] = (df["mom6_m"].astype("float64") * df["rating"].astype("float64"))
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = pd.DataFrame({
    "cusip": df["cusip_orig"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": df["value"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
