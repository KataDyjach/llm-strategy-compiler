import pandas as pd
import numpy as np
import os

def norm(s):
    return s.astype(str).str.strip().str.upper()

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = norm(panel["cusip"])
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"])

mom = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
mom["cusip"] = norm(mom["cusip"])
# first-of-month date stands for that calendar month -> month end
mom["date"] = (pd.to_datetime(mom["date"]) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
mom = mom.drop_duplicates(["cusip", "date"])

rat = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
rat["cusip"] = norm(rat["cusip"])
rat["date"] = (pd.to_datetime(rat["date"]) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
rat = rat.drop_duplicates(["cusip", "date"])

df = panel.merge(mom, on=["cusip", "date"], how="left").merge(rat, on=["cusip", "date"], how="left")
df["value"] = (df["mom6_m"].astype("float64") * df["rating"].astype("float64")).astype("float64")
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
