import pandas as pd
import numpy as np

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "fce_val", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ym"] = p["date"].dt.to_period("M")
p["fce"] = p["fce_val"].astype("float64")  # Int64 NA -> NaN
p["ind"] = p["ff17num"].astype("float64")
p = p[["cusip", "date", "ym", "fce", "ind"]]
p = p.drop_duplicates(["cusip", "ym"], keep="last")

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
m["ym"] = pd.to_datetime(m["date"]).dt.to_period("M")
m["mom"] = m["mom6_m"].astype("float64")
m = m[["cusip", "ym", "mom"]].drop_duplicates(["cusip", "ym"], keep="last")

d = p.merge(m, on=["cusip", "ym"], how="left")

elig = d["mom"].notna() & d["ind"].notna() & d["fce"].notna()
d["w"] = np.where(elig, np.maximum(d["fce"].fillna(0), 0) + 1e-12, 0.0)
d["wm"] = np.where(elig, d["w"] * d["mom"].fillna(0), 0.0)
g = d.groupby(["ym", "ind"])
sw = g["w"].transform("sum")
swm = g["wm"].transform("sum")
mean = swm / sw
d["value"] = np.where(elig & (sw > 0), d["mom"] - mean, np.nan)
d.loc[~elig, "value"] = np.nan

out = pd.DataFrame({
    "cusip": d["cusip"].astype(str),
    "date": d["date"].astype("datetime64[ns]"),
    "value": d["value"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
