import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permco"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["ym"] = link["date"].dt.to_period("M")
link["permco"] = link["permco"].astype("Int64")

c = pd.read_parquet("/inputs/crsp_monthly.parquet",
                    columns=["PERMNO", "SecurityType", "PERMCO", "MthCalDt", "MthCap"])
c = c[c["SecurityType"].fillna("") .str.upper() != "FUND"]
c["MthCap"] = c["MthCap"].where(c["MthCap"] > 0)
c["ym"] = pd.to_datetime(c["MthCalDt"]).dt.to_period("M")
# dedupe security-month, preferring rows with a valid cap
c = c.sort_values("MthCap", na_position="last")
c = c.drop_duplicates(["PERMNO", "ym"], keep="first")
iss = (c.groupby(["PERMCO", "ym"])["MthCap"]
         .sum(min_count=1).rename("value").reset_index())
iss["PERMCO"] = iss["PERMCO"].astype("Int64")

m = link.merge(iss, left_on=["permco", "ym"], right_on=["PERMCO", "ym"], how="left")
m["date"] = m["ym"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out = m[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out = out.sort_values("value", na_position="last").drop_duplicates(["cusip", "date"], keep="first")
out = out.sort_values(["cusip", "date"]).reset_index(drop=True)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
