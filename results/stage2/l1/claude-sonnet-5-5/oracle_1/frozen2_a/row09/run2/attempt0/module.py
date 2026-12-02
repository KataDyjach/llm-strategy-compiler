import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permco"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "PERMCO", "SecurityType", "MthCalDt", "MthCap"])

# Normalize keys
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["permco"] = link["permco"].astype("Int64")

# CRSP: drop funds, dedupe security-months, drop non-positive caps
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp = crsp[crsp["SecurityType"].fillna("") != "FUND"]
crsp = crsp.drop_duplicates(subset=["PERMNO", "month"])
crsp.loc[~(crsp["MthCap"] > 0), "MthCap"] = np.nan

# Issuer-level market cap: sum across all share classes of the PERMCO
issuer = (crsp.groupby(["PERMCO", "month"])["MthCap"]
          .sum(min_count=1).rename("value").reset_index())
issuer["PERMCO"] = issuer["PERMCO"].astype("Int64")

link = link.drop_duplicates(subset=["cusip", "month"])
out = link.merge(issuer, left_on=["permco", "month"], right_on=["PERMCO", "month"], how="left")
out["date"] = out["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")
out = out[["cusip", "date", "value"]]
out["cusip"] = out["cusip"].astype(str)

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
