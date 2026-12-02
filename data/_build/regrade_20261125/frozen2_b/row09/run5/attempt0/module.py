import pandas as pd
import numpy as np

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno", "permco"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "SecurityType", "PERMCO", "MthCalDt", "MthCap"])

# month key for crsp
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
# keep first record per PERMNO-month in input order (main extract precedes supplements)
crsp = crsp.drop_duplicates(subset=["PERMNO", "month"], keep="first")

# permco-level sum of positive caps for EQTY or missing type
elig = crsp[(crsp["SecurityType"].isna() | (crsp["SecurityType"] == "EQTY"))
            & (crsp["MthCap"] > 0)]
co = (elig.groupby(["PERMCO", "month"])["MthCap"].sum().rename("co_cap").reset_index())

pn = crsp[["PERMNO", "month", "MthCap"]].rename(columns={"MthCap": "pn_cap"})

link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link = link.drop_duplicates(subset=["cusip", "month"], keep="first")
link["PERMCO"] = link["permco"].astype("Int64")
link["PERMNO"] = link["permno"].astype("Int64")

co["PERMCO"] = co["PERMCO"].astype("Int64")
pn["PERMNO"] = pn["PERMNO"].astype("Int64")

m = link.merge(co, on=["PERMCO", "month"], how="left")
m = m.merge(pn, on=["PERMNO", "month"], how="left")
m["value"] = m["co_cap"].where(m["co_cap"].notna(), m["pn_cap"]).astype("float64")

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": m["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]"),
    "value": m["value"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
