import pandas as pd
import numpy as np

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno", "permco"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "SecurityType", "PERMCO", "MthCalDt", "MthCap", "source_file"])

# --- stock data: dedupe PERMNO-month, main extract first, then input order
crsp["_ord"] = np.arange(len(crsp))
sf = crsp["source_file"].astype("string").fillna("").str.lower()
crsp["_pri"] = np.where(sf.str.contains("main"), 0, 1)
crsp["month"] = pd.to_datetime(crsp["MthCalDt"].astype(str).str[:10]).dt.to_period("M").dt.to_timestamp()
crsp = crsp.sort_values(["_pri", "_ord"], kind="mergesort")
crsp = crsp.drop_duplicates(["PERMNO", "month"], keep="first")

# fallback: per PERMNO-month MthCap (any type / sign)
perm = crsp[["PERMNO", "month", "MthCap"]].rename(
    columns={"PERMNO": "permno", "MthCap": "cap_permno"})

# PERMCO sum of positive caps for EQTY or missing type
st = crsp["SecurityType"]
ok = (st.isna() | (st.astype("string").str.strip().str.upper() == "EQTY")) & (crsp["MthCap"] > 0)
co = (crsp[ok].groupby(["PERMCO", "month"], as_index=False)["MthCap"].sum()
      .rename(columns={"PERMCO": "permco", "MthCap": "cap_permco"}))

# --- link
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp()
link = link.drop_duplicates(["cusip", "month"], keep="first").reset_index(drop=True)
link["permno"] = link["permno"].astype("Int64")
link["permco"] = link["permco"].astype("Int64")

link = link.merge(co.astype({"permco": "Int64"}), on=["permco", "month"], how="left")
link = link.merge(perm.astype({"permno": "Int64"}), on=["permno", "month"], how="left")

val = link["cap_permco"].where(link["cap_permco"].notna(), link["cap_permno"])
out = pd.DataFrame({
    "cusip": link["cusip"].astype(object),
    "date": (link["month"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
    "value": val.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
