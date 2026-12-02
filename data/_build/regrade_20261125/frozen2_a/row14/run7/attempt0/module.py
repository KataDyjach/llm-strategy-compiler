import pandas as pd
import numpy as np
import os

mom = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
rat = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])

# Normalize keys
mom["key"] = mom["cusip"].astype(str).str.strip().str.upper()
rat["key"] = rat["cusip"].astype(str).str.strip().str.upper()

# mom6 dates are first-of-month and stand for that calendar month -> month end
mom["date"] = (pd.to_datetime(mom["date"]).astype("datetime64[ns]")
               + pd.offsets.MonthEnd(0))
mom["date"] = mom["date"].dt.normalize().astype("datetime64[ns]")
rat["date"] = pd.to_datetime(rat["date"]).astype("datetime64[ns]")
rat["date"] = (rat["date"] + pd.offsets.MonthEnd(0)).dt.normalize().astype("datetime64[ns]")

mom = mom.dropna(subset=["key"]).drop_duplicates(["key", "date"], keep="last")
rat = rat.dropna(subset=["key"]).drop_duplicates(["key", "date"], keep="last")

df = rat[["key", "date", "rating"]].merge(
    mom[["key", "date", "mom6_m"]], on=["key", "date"], how="left")
df["value"] = (df["mom6_m"].astype("float64") * df["rating"].astype("float64"))
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = pd.DataFrame({
    "cusip": df["key"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": df["value"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
