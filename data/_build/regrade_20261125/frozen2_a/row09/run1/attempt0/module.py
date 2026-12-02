import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permco"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "PERMCO", "SecurityType", "MthCalDt", "MthCap"])

# Exclude funds; keep equity and unknown types
crsp = crsp[crsp["SecurityType"].fillna("EQTY") != "FUND"].copy()
crsp["ym"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp.loc[~(crsp["MthCap"] > 0), "MthCap"] = np.nan

# One row per security-month (duplicates agree on MthCap)
sec = (crsp.groupby(["PERMNO", "PERMCO", "ym"], as_index=False)["MthCap"]
       .max())

# Issuer level: sum market cap across all share classes of the PERMCO
iss = (sec.groupby(["PERMCO", "ym"])["MthCap"]
       .sum(min_count=1)
       .rename("value")
       .reset_index()
       .rename(columns={"PERMCO": "permco"}))

link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link["ym"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["permco"] = link["permco"].astype("Int64")
iss["permco"] = iss["permco"].astype("Int64")

m = link.merge(iss, on=["permco", "ym"], how="left")
m["date"] = m["ym"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
m["value"] = m["value"].astype("float64")
m["cusip"] = m["cusip"].astype(str)
m = m[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])

os.makedirs("/output", exist_ok=True)
m.to_parquet("/output/result.parquet", index=False)
