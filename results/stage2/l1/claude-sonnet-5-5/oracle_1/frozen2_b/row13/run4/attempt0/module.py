import pandas as pd, numpy as np

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "fce_val", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p["fce"] = p["fce_val"].astype("float64")
p = p.drop(columns=["fce_val"]).drop_duplicates(["cusip", "date"], keep="last")

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(object).astype(str).str.strip().str.upper()
m["date"] = (pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0))
m["mom"] = m["mom6_m"].astype("float64")
m = m.drop(columns=["mom6_m"]).drop_duplicates(["cusip", "date"], keep="last")

d = p.merge(m, on=["cusip", "date"], how="outer")
d["ind"] = d["ff17num"]
ok = d["mom"].notna() & d["ind"].notna() & d["fce"].notna()
d["w"] = np.where(ok, np.maximum(d["fce"].fillna(0), 0) + 1e-12, np.nan)
d["wm"] = d["w"] * d["mom"]
g = d[ok].groupby(["date", "ind"])
agg = pd.DataFrame({"sw": g["w"].sum(), "swm": g["wm"].sum()}).reset_index()
agg["mean"] = agg["swm"] / agg["sw"]
d = d.merge(agg[["date", "ind", "mean"]], on=["date", "ind"], how="left")
d["value"] = np.where(ok, d["mom"] - d["mean"], np.nan)
out = d[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
