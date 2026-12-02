import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permco"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "PERMCO", "SecurityType", "MthCalDt", "MthCap"])

# Clean CRSP: drop funds, dedupe security-months, then sum share classes per issuer-month
crsp = crsp[crsp["SecurityType"].fillna("") != "FUND"].copy()
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp = crsp.dropna(subset=["MthCap"])
crsp = crsp.drop_duplicates(subset=["PERMNO", "month"])
issuer = (crsp.groupby(["PERMCO", "month"])["MthCap"].sum(min_count=1)
          .rename("value").reset_index())
issuer.loc[issuer["value"] <= 0, "value"] = np.nan

# Link
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper().astype(object)
link["date"] = pd.to_datetime(link["date"])
link["month"] = link["date"].dt.to_period("M")
link["permco"] = link["permco"].astype("Int64")
link = link.dropna(subset=["permco"]).copy()
link["PERMCO"] = link["permco"].astype("int64")

out = link.merge(issuer, on=["PERMCO", "month"], how="left")
out["date"] = out["month"].dt.to_timestamp("M").astype("datetime64[ns]")
out = out[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(subset=["cusip", "date"]).reset_index(drop=True)

# Include bond-months without a link as NaN
full = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date"])
full["cusip"] = full["cusip"].astype("string").str.strip().str.upper().astype(object)
full["date"] = (pd.to_datetime(full["date"]).dt.to_period("M")
                .dt.to_timestamp("M").astype("datetime64[ns]"))
full = full.drop_duplicates()
out = full.merge(out, on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
