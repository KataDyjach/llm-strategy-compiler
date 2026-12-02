import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ff17num"])
panel["cusip"] = panel["cusip"].astype(object)
panel = panel[panel["cusip"].notna()].copy()
panel["cusip"] = panel["cusip"].astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).dt.as_unit("ns")
panel["date"] = panel["date"] + pd.offsets.MonthEnd(0)
panel = panel.drop_duplicates(["cusip", "date"], keep="last")

mom = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
mom["cusip"] = mom["cusip"].astype(str).str.strip().str.upper()
mom["date"] = pd.to_datetime(mom["date"]).dt.as_unit("ns")
mom["date"] = mom["date"] + pd.offsets.MonthEnd(0)
mom["mom6_m"] = mom["mom6_m"].astype("float64")
mom.loc[~np.isfinite(mom["mom6_m"]), "mom6_m"] = np.nan
mom = mom.drop_duplicates(["cusip", "date"], keep="last")

df = mom.merge(panel, on=["cusip", "date"], how="left")
df["ff17num"] = df["ff17num"].astype("float64")

valid = df["ff17num"].notna() & df["mom6_m"].notna()
avg = df[valid].groupby(["date", "ff17num"])["mom6_m"].mean().rename("ind_avg").reset_index()
df = df.merge(avg, on=["date", "ff17num"], how="left")
df["value"] = (df["mom6_m"] - df["ind_avg"]).astype("float64")
df.loc[df["ff17num"].isna(), "value"] = np.nan

out = df[["cusip", "date", "value"]].copy()
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
