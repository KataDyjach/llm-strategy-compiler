import os
import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno", "permco"])
crsp = pd.read_parquet(
    "/inputs/crsp_monthly.parquet",
    columns=["PERMNO", "SecurityType", "PERMCO", "MthCalDt", "MthCap", "source_file"],
)

# --- stock data: month key, dedupe keeping first record (main extract before supplements)
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M").dt.to_timestamp()
crsp["_order"] = np.arange(len(crsp))
sf = crsp["source_file"].astype("string").str.lower()
crsp["_prio"] = np.where(sf.str.contains("main", na=False), 0, 1)
crsp = crsp.sort_values(["_prio", "_order"], kind="mergesort")
crsp = crsp.drop_duplicates(["PERMNO", "month"], keep="first")

# --- issuer-level: sum of positive MthCap over EQTY / missing type securities
st = crsp["SecurityType"].astype("string").str.strip().str.upper()
ok = st.isna() | (st == "EQTY")
q = crsp[ok & (crsp["MthCap"] > 0)]
permco_cap = (
    q.groupby(["PERMCO", "month"])["MthCap"].sum(min_count=1).rename("co_cap").reset_index()
)

# --- security-level fallback
perm_cap = crsp[["PERMNO", "month", "MthCap"]].rename(columns={"MthCap": "sec_cap"})

# --- link
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp()
link["permno"] = link["permno"].astype("Int64")
link["permco"] = link["permco"].astype("Int64")
link = link.drop_duplicates(["cusip", "month"], keep="first").reset_index(drop=True)

link["_permno"] = link["permno"].astype("float64")
link["_permco"] = link["permco"].astype("float64")
permco_cap["PERMCO"] = permco_cap["PERMCO"].astype("float64")
perm_cap["PERMNO"] = perm_cap["PERMNO"].astype("float64")

m = link.merge(permco_cap, left_on=["_permco", "month"], right_on=["PERMCO", "month"], how="left")
m = m.merge(perm_cap, left_on=["_permno", "month"], right_on=["PERMNO", "month"], how="left")

val = m["co_cap"].where(m["co_cap"].notna(), m["sec_cap"])
# unavailable link -> missing
val = val.where(m["permno"].notna() | m["permco"].notna())

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": (m["month"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
