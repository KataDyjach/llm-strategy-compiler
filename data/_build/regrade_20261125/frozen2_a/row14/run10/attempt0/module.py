import pandas as pd
import numpy as np
import os

def norm(s):
    return s.astype(str).str.strip().str.upper()

def month_end(d):
    d = pd.to_datetime(d).astype("datetime64[ns]")
    return d + pd.offsets.MonthEnd(0)

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object)
panel["key"] = norm(panel["cusip"])
panel["date"] = month_end(panel["date"])

mom = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
mom["key"] = norm(mom["cusip"])
mom["date"] = month_end(mom["date"])
mom["mom6_m"] = mom["mom6_m"].astype("float64")
mom = mom.drop_duplicates(["key", "date"], keep="last")[["key", "date", "mom6_m"]]

rat = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
rat["key"] = norm(rat["cusip"])
rat["date"] = month_end(rat["date"])
rat = rat.drop_duplicates(["key", "date"], keep="last")[["key", "date", "rating"]]

panel = panel.drop_duplicates(["key", "date"], keep="last")
df = panel.merge(mom, on=["key", "date"], how="left").merge(rat, on=["key", "date"], how="left")
df["value"] = (df["mom6_m"] * df["rating"].astype("float64")).astype("float64")
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
