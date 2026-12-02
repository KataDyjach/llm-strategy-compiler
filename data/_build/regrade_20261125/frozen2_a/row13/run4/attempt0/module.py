import numpy as np
import pandas as pd

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ff17num"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel["ym"] = panel["date"].dt.to_period("M")
panel = panel[["cusip", "ym", "ff17num"]].drop_duplicates(["cusip", "ym"], keep="last")

mom = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
mom["cusip"] = mom["cusip"].astype(object).astype(str).str.strip().str.upper()
mom["ym"] = pd.to_datetime(mom["date"]).dt.to_period("M")
mom = mom.drop(columns="date").drop_duplicates(["cusip", "ym"], keep="last")
mom["mom6_m"] = mom["mom6_m"].astype("float64").replace([np.inf, -np.inf], np.nan)

df = mom.merge(panel, on=["cusip", "ym"], how="left")
df["ind_mean"] = df.groupby(["ym", "ff17num"])["mom6_m"].transform("mean")
df["value"] = (df["mom6_m"] - df["ind_mean"]).astype("float64")
df.loc[df["ff17num"].isna(), "value"] = np.nan

df["date"] = df["ym"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
