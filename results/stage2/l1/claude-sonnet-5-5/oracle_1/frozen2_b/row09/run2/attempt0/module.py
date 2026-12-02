import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno", "permco"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "SecurityType", "PERMCO", "MthCalDt", "MthCap", "source_file"])

# ---- CRSP: dedupe PERMNO-month, main extract first, then input order
crsp["_ord"] = np.arange(len(crsp))
sf = crsp["source_file"].astype("string").str.lower().fillna("")
crsp["_pri"] = np.where(sf.str.contains("main"), 0, 1)
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp = crsp.sort_values(["_pri", "_ord"], kind="mergesort")
crsp = crsp.drop_duplicates(["PERMNO", "month"], keep="first")

# ---- PERMCO-month total: positive MthCap, EQTY or missing type
st = crsp["SecurityType"].astype("string").str.strip().str.upper()
ok = (st.isna() | (st == "EQTY") | (st == "")).to_numpy() & (crsp["MthCap"] > 0).to_numpy()
tot = (crsp[ok].groupby(["PERMCO", "month"])["MthCap"].sum(min_count=1)
       .rename("tot").reset_index())
tot = tot[tot["tot"].notna()]
pm = crsp[["PERMNO", "month", "MthCap"]].rename(columns={"MthCap": "pcap"})

# ---- link
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link = link.drop_duplicates(["cusip", "month"], keep="first").copy()
link["permno"] = link["permno"].astype("Int64")
link["permco"] = link["permco"].astype("Int64")

df = link.copy()
df["PERMCO"] = df["permco"].astype("float64")
df["PERMNO"] = df["permno"].astype("float64")
tot["PERMCO"] = tot["PERMCO"].astype("float64")
pm["PERMNO"] = pm["PERMNO"].astype("float64")
df = df.merge(tot, on=["PERMCO", "month"], how="left")
df = df.merge(pm, on=["PERMNO", "month"], how="left")
val = df["tot"].where(df["tot"].notna(), df["pcap"])
df["value"] = val.astype("float64")

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": (df["month"].dt.to_timestamp() + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
    "value": df["value"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
