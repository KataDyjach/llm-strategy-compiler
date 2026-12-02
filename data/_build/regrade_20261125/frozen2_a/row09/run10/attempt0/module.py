import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permco"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "PERMCO", "SecurityType", "MthCalDt", "MthCap"])

# Normalize keys
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["permco"] = link["permco"].astype("Int64")

crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")

# Drop fund securities (any row flagged FUND for that permno-month)
crsp["is_fund"] = (crsp["SecurityType"].astype("string").str.strip().str.upper() == "FUND")
fund_flag = crsp.groupby(["PERMNO", "month"])["is_fund"].transform("max")
crsp = crsp[~fund_flag]

# Deduplicate security-month (MthCap and PERMCO agree within duplicates)
crsp = crsp.dropna(subset=["MthCap"])
crsp = crsp[crsp["MthCap"] > 0]
sec = crsp.drop_duplicates(["PERMNO", "month"])[["PERMNO", "PERMCO", "month", "MthCap"]]

# Issuer-level market cap: sum over all the issuer's common securities (thousands USD)
issuer = (sec.groupby(["PERMCO", "month"], as_index=False)["MthCap"].sum()
          .rename(columns={"PERMCO": "permco", "MthCap": "value"}))
issuer["permco"] = issuer["permco"].astype("Int64")

out = link.merge(issuer, on=["permco", "month"], how="left")
out = out.drop_duplicates(["cusip", "month"])
out["date"] = out["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")
out = out[["cusip", "date", "value"]]

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
