import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permco"])
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper().astype(object)
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["month"] = link["date"].dt.to_period("M")

crsp = pd.read_parquet(
    "/inputs/crsp_monthly.parquet",
    columns=["PERMNO", "SecurityType", "PERMCO", "MthCalDt", "MthCap"],
)
# exclude funds; keep equity share classes and unlabeled securities
st = crsp["SecurityType"].astype("string").str.strip().str.upper()
crsp = crsp[~(st == "FUND").fillna(False).to_numpy()]
crsp = crsp[crsp["MthCap"].notna() & (crsp["MthCap"] > 0)]
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")

# one row per security-month (duplicates carry identical caps)
sec = crsp.groupby(["PERMNO", "month"], as_index=False).agg(
    PERMCO=("PERMCO", "first"), cap=("MthCap", "max")
)
# issuer-level market cap: sum across all share classes of the permco
iss = sec.groupby(["PERMCO", "month"], as_index=False)["cap"].sum(min_count=1)
iss = iss.rename(columns={"PERMCO": "permco", "cap": "value"})
iss["permco"] = iss["permco"].astype("int64")

link = link[link["permco"].notna()].copy()
link["permco"] = link["permco"].astype("int64")
out = link.merge(iss, on=["permco", "month"], how="left")
out["date"] = (out["month"].dt.to_timestamp("M")).astype("datetime64[ns]")
out["date"] = out["date"].dt.normalize()
out = out[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"], keep="first")

# include bond-months without a link as NaN
full = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date"])
full["cusip"] = full["cusip"].astype("string").str.strip().str.upper().astype(object)
full["date"] = (pd.to_datetime(full["date"]).dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]").dt.normalize()
full = full.drop_duplicates()
out = full.merge(out, on=["cusip", "date"], how="left")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
