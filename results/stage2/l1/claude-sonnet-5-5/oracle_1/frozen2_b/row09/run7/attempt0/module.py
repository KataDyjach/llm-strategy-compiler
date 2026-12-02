import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno", "permco"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "SecurityType", "PERMCO", "MthCalDt", "MthCap", "source_file"])

# order: main extract first, then supplements, preserving input order otherwise
crsp["_ord"] = np.arange(len(crsp))
sf = crsp["source_file"].astype(str)
is_main = sf.str.lower().str.contains("main")
crsp["_rank"] = np.where(is_main, 0, 1) if is_main.any() else 0
crsp = crsp.sort_values(["_rank", "_ord"], kind="mergesort")

crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp = crsp.drop_duplicates(["PERMNO", "month"], keep="first")

# PERMCO-level sum of positive caps for EQTY / missing type
st = crsp["SecurityType"]
ok = (st.isna() | (st.astype(str).str.strip().str.upper() == "EQTY")) & (crsp["MthCap"] > 0)
co = (crsp[ok].groupby(["PERMCO", "month"])["MthCap"].sum().rename("co_cap").reset_index())

pn = crsp[["PERMNO", "month", "MthCap"]].rename(columns={"MthCap": "pn_cap"})

link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = link["date"].dt.to_period("M")
link["PERMNO"] = link["permno"].astype("Int64")
link["PERMCO"] = link["permco"].astype("Int64")

link = link.merge(co.assign(PERMCO=co["PERMCO"].astype("Int64")), on=["PERMCO", "month"], how="left")
link = link.merge(pn.assign(PERMNO=pn["PERMNO"].astype("Int64")), on=["PERMNO", "month"], how="left")

link["value"] = link["co_cap"].where(link["co_cap"].notna(), link["pn_cap"]).astype("float64")
link["date"] = link["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")

out = link[["cusip", "date", "value"]].copy()
# at most one value per bond-month: prefer non-missing
out = out.sort_values(["cusip", "date", "value"], na_position="last", kind="mergesort")
out = out.drop_duplicates(["cusip", "date"], keep="first")
out["value"] = out["value"].astype("float64")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
