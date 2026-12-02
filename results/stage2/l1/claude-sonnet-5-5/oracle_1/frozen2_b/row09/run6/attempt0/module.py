import os
import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno", "permco"])
crsp = pd.read_parquet(
    "/inputs/crsp_monthly.parquet",
    columns=["PERMNO", "SecurityType", "PERMCO", "MthCalDt", "MthCap", "source_file"],
)

# --- CRSP: dedupe PERMNO-month, keep first record (main extract first, then input order)
crsp = crsp.reset_index(drop=True)
crsp["order"] = np.arange(len(crsp))
sf = crsp["source_file"].astype("string").fillna("")
is_main = sf.str.lower().str.contains("main").to_numpy()
crsp["prio"] = np.where(is_main, 0, 1)
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M").dt.to_timestamp()
crsp = crsp.sort_values(["prio", "order"], kind="mergesort")
crsp = crsp.drop_duplicates(["PERMNO", "month"], keep="first")

# --- PERMCO-month sum of positive caps for EQTY / missing security type
st = crsp["SecurityType"].astype("string")
elig = crsp[(st.isna() | (st.str.strip().str.upper() == "EQTY")) & (crsp["MthCap"] > 0)]
co = (
    elig.groupby(["PERMCO", "month"])["MthCap"].sum().rename("co_cap").reset_index()
    .rename(columns={"PERMCO": "permco"})
)
pn = crsp[["PERMNO", "month", "MthCap"]].rename(columns={"PERMNO": "permno", "MthCap": "pn_cap"})

# --- Link
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp()
link["permco"] = link["permco"].astype("Int64")
link["permno"] = link["permno"].astype("Int64")
link = link.drop_duplicates(["cusip", "month"], keep="first").reset_index(drop=True)

co["permco"] = co["permco"].astype("Int64")
pn["permno"] = pn["permno"].astype("Int64")

m = link.merge(co, on=["permco", "month"], how="left")
m = m.merge(pn, on=["permno", "month"], how="left")
val = m["co_cap"].where(m["co_cap"].notna(), m["pn_cap"])
m["value"] = val.astype("float64")

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": (m["month"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
    "value": m["value"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
