import pandas as pd
import numpy as np
import os

def norm(s):
    return s.astype(str).str.strip().str.upper()

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object)
panel = panel[panel["cusip"].notna()].copy()
panel["cusip"] = panel["cusip"].astype(str)
panel["key"] = norm(panel["cusip"])
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
panel = panel.drop_duplicates(["key", "date"])

mom = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
mom["key"] = norm(mom["cusip"].astype(object))
mom["date"] = (pd.to_datetime(mom["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0))
mom["mom6_m"] = mom["mom6_m"].astype("float64")
mom = mom.drop_duplicates(["key", "date"])[["key", "date", "mom6_m"]]

rat = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
rat["key"] = norm(rat["cusip"].astype(object))
rat["date"] = pd.to_datetime(rat["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
rat["rating"] = rat["rating"].astype("float64")
rat = rat.drop_duplicates(["key", "date"])[["key", "date", "rating"]]

df = panel.merge(mom, on=["key", "date"], how="left").merge(rat, on=["key", "date"], how="left")
df["value"] = (df["mom6_m"] * df["rating"]).astype("float64")

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
