import numpy as np
import pandas as pd
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno", "permco"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "SecurityType", "PERMCO", "MthCalDt", "MthCap", "source_file"])

# ---- stock data: order (main extract before supplements, stable), dedupe PERMNO-month
crsp = crsp.reset_index(drop=True)
sf = crsp["source_file"].astype("string").str.lower().fillna("")
if sf.str.contains("main").any():
    prio = np.where(sf.str.contains("main"), 0, 1)
else:
    prio = np.zeros(len(crsp), dtype=int)
crsp["_prio"] = prio
crsp["_ord"] = np.arange(len(crsp))
crsp["month"] = pd.to_datetime(crsp["MthCalDt"].astype(str).str.slice(0, 10)).dt.to_period("M").dt.to_timestamp()
crsp = crsp.sort_values(["_prio", "_ord"], kind="mergesort")
crsp = crsp.drop_duplicates(["PERMNO", "month"], keep="first")

# ---- permco-month sum of positive caps over EQTY / missing type
st = crsp["SecurityType"].astype("string").str.strip().str.upper()
ok = (st.isna() | (st == "EQTY")) & (crsp["MthCap"] > 0)
sub = crsp[ok.fillna(False).to_numpy()]
co = sub.groupby(["PERMCO", "month"], as_index=False)["MthCap"].sum().rename(
    columns={"PERMCO": "permco", "MthCap": "cap_co"})

pn = crsp[["PERMNO", "month", "MthCap"]].rename(columns={"PERMNO": "permno", "MthCap": "cap_pn"})

# ---- link
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp()
link = link.drop_duplicates(["cusip", "month"], keep="first")
link["permno"] = link["permno"].astype("Int64")
link["permco"] = link["permco"].astype("Int64")

m = link.merge(co.assign(permco=co["permco"].astype("Int64")), on=["permco", "month"], how="left")
m = m.merge(pn.assign(permno=pn["permno"].astype("Int64")), on=["permno", "month"], how="left")
val = m["cap_co"].where(m["cap_co"].notna(), m["cap_pn"])
# unavailable link -> missing
val = val.where(m["permco"].notna() | m["permno"].notna())
# if permco missing but permno present, fallback already handled via cap_pn

out = pd.DataFrame({
    "cusip": m["cusip"].astype(object),
    "date": (m["month"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
    "value": val.astype("float64").to_numpy(),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
