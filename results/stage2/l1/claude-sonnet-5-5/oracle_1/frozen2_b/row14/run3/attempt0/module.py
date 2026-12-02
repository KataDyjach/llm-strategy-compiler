import pandas as pd
import numpy as np

mom = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
rat = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])

mom["cusip"] = mom["cusip"].astype(object).astype(str).str.strip().str.upper()
rat["cusip"] = rat["cusip"].astype(object).astype(str).str.strip().str.upper()

# mom date = first of month, represents that calendar month -> month end
mom["date"] = (pd.to_datetime(mom["date"]).dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
rat["date"] = (pd.to_datetime(rat["date"]).dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")

mom = mom.drop_duplicates(["cusip", "date"], keep="last")
rat = rat.drop_duplicates(["cusip", "date"], keep="last")

df = rat.merge(mom, on=["cusip", "date"], how="outer")
df["value"] = (df["mom6_m"].astype("float64") * df["rating"].astype("float64"))
df["value"] = df["value"].replace([np.inf, -np.inf], np.nan)

out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
