import pandas as pd
import numpy as np
import os

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "fce_val", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p["fce"] = p["fce_val"].astype("float64")
p = p.drop(columns=["fce_val"])
p = p.drop_duplicates(["cusip", "date"], keep="last")

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
m["date"] = (pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0))
m["mom"] = m["mom6_m"].astype("float64")
m = m.drop(columns=["mom6_m"]).drop_duplicates(["cusip", "date"], keep="last")

d = p.merge(m, on=["cusip", "date"], how="left")
ind = d["ff17num"]
ind = ind.where((ind >= 1) & (ind <= 17))
d["ind"] = ind

ok = d["mom"].notna() & d["ind"].notna() & d["fce"].notna()
w = np.where(ok, np.maximum(d["fce"].fillna(0).values, 0.0) + 1e-12, 0.0)
mom = d["mom"].fillna(0).values
d["w"] = w
d["wm"] = w * mom
d["ind_k"] = d["ind"].fillna(-1)
g = d.groupby(["date", "ind_k"])
sw = g["w"].transform("sum")
swm = g["wm"].transform("sum")
mean = np.where(sw > 0, swm / sw.where(sw > 0, 1.0), np.nan)
val = np.where(ok, d["mom"].values - mean, np.nan)

out = pd.DataFrame({
    "cusip": d["cusip"].astype(str).values,
    "date": pd.to_datetime(d["date"]).values.astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
