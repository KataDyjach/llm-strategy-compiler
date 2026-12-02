import pandas as pd
import numpy as np

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "fce_val", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["fce_val"] = p["fce_val"].astype("float64")
p["ym"] = p["date"].dt.to_period("M")

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
m["ym"] = pd.to_datetime(m["date"]).dt.to_period("M")
m = m[["cusip", "ym", "mom6_m"]].drop_duplicates(["cusip", "ym"])

p = p.drop_duplicates(["cusip", "ym"])
d = p.merge(m, on=["cusip", "ym"], how="left")

mom = d["mom6_m"].astype("float64")
fce = d["fce_val"]
ind = d["ff17num"]
elig = mom.notna() & fce.notna() & ind.notna()
w = np.where(elig, np.maximum(fce.fillna(0).values, 0) + 1e-12, 0.0)
mm = np.where(elig, mom.fillna(0).values, 0.0)
tmp = pd.DataFrame({"ym": d["ym"].values, "ind": ind.values, "w": w, "wm": w * mm})
g = tmp.groupby(["ym", "ind"], sort=False)
sw = g["w"].transform("sum")
swm = g["wm"].transform("sum")
mean = swm / sw
val = np.where(elig, mom.values - mean.values, np.nan)

out = pd.DataFrame({
    "cusip": d["cusip"].astype(str).values,
    "date": d["date"].values.astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
