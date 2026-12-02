import pandas as pd, numpy as np

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permco"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link = link.drop_duplicates(["cusip", "month"])

crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "PERMCO", "SecurityType", "MthCalDt", "MthCap"])
crsp = crsp[crsp["SecurityType"].isna() | (crsp["SecurityType"].astype(str).str.upper() != "FUND")]
crsp = crsp[crsp["MthCap"].notna() & (crsp["MthCap"] > 0)]
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
# one row per security-month (duplicates agree)
sec = crsp.groupby(["PERMCO", "PERMNO", "month"], as_index=False)["MthCap"].max()
# issuer (permco) market cap = sum of all its securities' caps
iss = sec.groupby(["PERMCO", "month"], as_index=False)["MthCap"].sum()
iss = iss.rename(columns={"PERMCO": "permco", "MthCap": "value"})

link["permco"] = link["permco"].astype("Int64")
iss["permco"] = iss["permco"].astype("Int64")
out = link.merge(iss, on=["permco", "month"], how="left")
out["date"] = out["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")
out = out[["cusip", "date", "value"]]

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
