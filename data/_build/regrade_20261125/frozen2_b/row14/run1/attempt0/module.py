import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str)
panel["key"] = panel["cusip"].str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["key", "date"])

mom = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
mom["key"] = mom["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(mom["date"]).astype("datetime64[ns]")
mom["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
mom["date"] = mom["date"].dt.normalize()
mom = mom.drop_duplicates(["key", "date"])[["key", "date", "mom6_m"]]

rat = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
rat["key"] = rat["cusip"].astype(str).str.strip().str.upper()
rat["date"] = pd.to_datetime(rat["date"]).astype("datetime64[ns]")
rat = rat.drop_duplicates(["key", "date"])[["key", "date", "rating"]]

df = panel.merge(mom, on=["key", "date"], how="left").merge(rat, on=["key", "date"], how="left")
df["value"] = (df["mom6_m"].astype("float64") * df["rating"].astype("float64"))
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
