import pandas as pd
import numpy as np
import os

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ff17num"])
p["cusip_raw"] = p["cusip"].astype(object).astype(str)
p["key"] = p["cusip_raw"].str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ym"] = p["date"].dt.to_period("M")
p = p[["cusip_raw", "key", "date", "ym", "ff17num"]]
p = p.drop_duplicates(["key", "ym"], keep="last")

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["key"] = m["cusip"].astype(str).str.strip().str.upper()
m["ym"] = pd.to_datetime(m["date"]).astype("datetime64[ns]").dt.to_period("M")
m["mom6_m"] = m["mom6_m"].astype("float64")
m = m[["key", "ym", "mom6_m"]].drop_duplicates(["key", "ym"], keep="last")

d = p.merge(m, on=["key", "ym"], how="left")
d["ind"] = d["ff17num"]
valid = d["ind"].notna() & d["mom6_m"].notna()
avg = d[valid].groupby(["ym", "ind"])["mom6_m"].mean().rename("ind_avg").reset_index()
d = d.merge(avg, on=["ym", "ind"], how="left")
d["value"] = (d["mom6_m"] - d["ind_avg"]).astype("float64")
d.loc[~valid, "value"] = np.nan

out = pd.DataFrame({
    "cusip": d["cusip_raw"].astype(str),
    "date": d["date"].astype("datetime64[ns]"),
    "value": d["value"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
