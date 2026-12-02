import pandas as pd
import numpy as np
import os

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "fce_val", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p["fce"] = p["fce_val"].astype("float64")  # Int64 NA -> NaN
p["ind"] = p["ff17num"].astype("float64")
p = p[["cusip", "date", "fce", "ind"]].drop_duplicates(["cusip", "date"], keep="last")

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(object).astype(str).str.strip().str.upper()
m["date"] = pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
m["mom"] = m["mom6_m"].astype("float64")
m = m[["cusip", "date", "mom"]].drop_duplicates(["cusip", "date"], keep="last")

d = p.merge(m, on=["cusip", "date"], how="left")
elig = d["mom"].notna() & d["ind"].notna() & d["fce"].notna()
d["w"] = np.where(elig, np.maximum(d["fce"].fillna(0).values, 0) + 1e-12, 0.0)
d["wm"] = np.where(elig, d["w"] * d["mom"].fillna(0).values, 0.0)
d["ind_k"] = d["ind"].fillna(-1)
g = d.groupby(["date", "ind_k"])
sw = g["w"].transform("sum")
swm = g["wm"].transform("sum")
mean = swm / sw
d["value"] = np.where(elig & (sw > 0), d["mom"] - mean, np.nan).astype("float64")

out = d[["cusip", "date", "value"]].copy()
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
