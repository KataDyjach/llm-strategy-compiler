import os
import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permco"])
crsp = pd.read_parquet(
    "/inputs/crsp_monthly.parquet",
    columns=["PERMNO", "PERMCO", "SecurityType", "MthCalDt", "MthCap"],
)

# Clean CRSP: drop funds, dedupe security-months, sum share classes by issuer (PERMCO)
crsp = crsp[crsp["SecurityType"].isna() | (crsp["SecurityType"] != "FUND")].copy()
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp["MthCap"] = crsp["MthCap"].where(crsp["MthCap"] > 0)
crsp = crsp.sort_values(["PERMNO", "month", "MthCap"], na_position="last")
crsp = crsp.drop_duplicates(["PERMNO", "month"], keep="first")
issuer = (
    crsp.groupby(["PERMCO", "month"])["MthCap"]
    .sum(min_count=1)
    .rename("value")
    .reset_index()
)

# Link: bond-month -> permco for that calendar month
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["permco"] = link["permco"].astype("Int64")
link = link.drop_duplicates(["cusip", "month"], keep="first")

issuer["PERMCO"] = issuer["PERMCO"].astype("Int64")
m = link.merge(issuer, left_on=["permco", "month"], right_on=["PERMCO", "month"], how="left")
m["date"] = m["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
m["value"] = m["value"].astype("float64")

out = m[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
