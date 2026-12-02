import os
import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno", "permco"])
crsp = pd.read_parquet(
    "/inputs/crsp_monthly.parquet",
    columns=["PERMNO", "SecurityType", "PERMCO", "MthCalDt", "MthCap", "source_file"],
)

# ---- link keys
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["permno"] = link["permno"].astype("Int64")
link["permco"] = link["permco"].astype("Int64")
link = link.drop_duplicates(["cusip", "month"], keep="first").reset_index(drop=True)

# ---- CRSP: dedupe per PERMNO-month, main extract first, then input order
crsp["order"] = np.arange(len(crsp))
sf = crsp["source_file"].astype(str).str.lower()
crsp["rank"] = np.where(sf.str.contains("main"), 0, 1)
crsp["month"] = pd.to_datetime(crsp["MthCalDt"].str.slice(0, 10)).dt.to_period("M")
crsp = crsp.sort_values(["rank", "order"], kind="stable")
crsp = crsp.drop_duplicates(["PERMNO", "month"], keep="first")

# ---- PERMCO-level sum of positive caps of EQTY / missing-type securities
st = crsp["SecurityType"]
ok = (st.isna() | (st.astype(str).str.strip().str.upper() == "EQTY")) & (crsp["MthCap"] > 0)
co = (
    crsp[ok]
    .groupby(["PERMCO", "month"])["MthCap"]
    .sum()
    .rename("co_cap")
    .reset_index()
)
co["PERMCO"] = co["PERMCO"].astype("int64")

# ---- PERMNO-level cap (fallback)
pn = crsp[["PERMNO", "month", "MthCap"]].rename(columns={"MthCap": "pn_cap"})

link["permco_i"] = link["permco"].astype("float64")
link["permno_i"] = link["permno"].astype("float64")
co["PERMCO"] = co["PERMCO"].astype("float64")
pn["PERMNO"] = pn["PERMNO"].astype("float64")

m = link.merge(co, left_on=["permco_i", "month"], right_on=["PERMCO", "month"], how="left")
m = m.merge(pn, left_on=["permno_i", "month"], right_on=["PERMNO", "month"], how="left")

value = m["co_cap"].where(m["co_cap"].notna(), m["pn_cap"])
out = pd.DataFrame(
    {
        "cusip": m["cusip"].astype(str),
        "date": m["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]"),
        "value": value.astype("float64"),
    }
)
out = out.drop_duplicates(["cusip", "date"], keep="first")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
