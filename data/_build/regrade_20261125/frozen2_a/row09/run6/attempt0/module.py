import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permco"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "PERMCO", "SecurityType", "MthCalDt", "MthCap"])

# Clean CRSP: drop funds, dedupe security-months, then sum share classes per issuer (PERMCO)
crsp = crsp[crsp["SecurityType"].isna() | (crsp["SecurityType"] != "FUND")].copy()
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp = crsp.dropna(subset=["MthCap"])
crsp = crsp[crsp["MthCap"] > 0]
crsp = crsp.drop_duplicates(subset=["PERMNO", "month"])
issuer = (crsp.groupby(["PERMCO", "month"])["MthCap"].sum(min_count=1)
          .rename("value").reset_index())
issuer["PERMCO"] = issuer["PERMCO"].astype("int64")

link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link = link.drop_duplicates(subset=["cusip", "month"])
link["permco_n"] = link["permco"].astype("Int64")

m = link.merge(issuer, left_on=["permco_n", "month"], right_on=["PERMCO", "month"], how="left")
m["date"] = m["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out = m[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
