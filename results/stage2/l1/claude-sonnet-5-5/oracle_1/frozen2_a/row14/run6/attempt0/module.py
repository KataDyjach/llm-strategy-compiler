import numpy as np
import pandas as pd

def norm(s):
    return s.astype(str).str.strip().str.upper()

# Panel: key universe (calendar month ends)
panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object)
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel["key"] = norm(panel["cusip"])
panel["date"] = panel["date"] + pd.offsets.MonthEnd(0)

rat = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
rat["key"] = norm(rat["cusip"])
rat["date"] = pd.to_datetime(rat["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
rat = rat[["key", "date", "rating"]].drop_duplicates(["key", "date"])

mom = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
mom["key"] = norm(mom["cusip"])
# first-of-month date stands for that calendar month -> month end of same month
mom["date"] = pd.to_datetime(mom["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
mom = mom[["key", "date", "mom6_m"]].drop_duplicates(["key", "date"])

df = panel.drop_duplicates(["key", "date"])
df = df.merge(rat, on=["key", "date"], how="left").merge(mom, on=["key", "date"], how="left")
df["value"] = (df["mom6_m"].astype("float64") * df["rating"].astype("float64"))
df["value"] = df["value"].replace([np.inf, -np.inf], np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": df["value"].astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
