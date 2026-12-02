import pandas as pd
import numpy as np
import os

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "fce_val", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["fce_val"] = p["fce_val"].astype("float64")
p["ym"] = p["date"].dt.to_period("M")

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
m["ym"] = pd.to_datetime(m["date"]).dt.to_period("M")
m = m[["cusip", "ym", "mom6_m"]].drop_duplicates(["cusip", "ym"], keep="last")

p = p.drop_duplicates(["cusip", "ym"], keep="last")
d = p.merge(m, on=["cusip", "ym"], how="left")
d["mom"] = d["mom6_m"].astype("float64")

elig = d["mom"].notna() & d["ff17num"].notna() & d["fce_val"].notna()
d["w"] = np.where(elig, np.maximum(d["fce_val"], 0) + 1e-12, np.nan)
d["wm"] = d["w"] * d["mom"]
d["ind"] = d["ff17num"]

g = d[elig].groupby(["ym", "ind"])
s = g[["wm", "w"]].sum()
s["mean"] = s["wm"] / s["w"]
s = s[["mean"]].reset_index()
d = d.merge(s, on=["ym", "ind"], how="left")
d["value"] = np.where(elig, d["mom"] - d["mean"], np.nan).astype("float64")

d["date"] = d["ym"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out = d[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
