import pandas as pd, numpy as np, os

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ff17num"])
p["cusip"] = p["cusip"].astype(object).where(p["cusip"].notna(), None)
p = p[p["cusip"].notna()].copy()
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p = p.drop_duplicates(["cusip", "date"], keep="last")

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m = m[m["cusip"].notna()].copy()
m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
# supplied date is first of month and stands for that calendar month -> month end
m["date"] = (pd.to_datetime(m["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0))
m["mom6_m"] = m["mom6_m"].astype("float64")
m = m.drop_duplicates(["cusip", "date"], keep="last")

d = m.merge(p, on=["cusip", "date"], how="left")
d["ind"] = d["ff17num"]
ok = d["mom6_m"].notna() & d["ind"].notna()
avg = d[ok].groupby(["date", "ind"])["mom6_m"].mean().rename("avg").reset_index()
d = d.merge(avg, on=["date", "ind"], how="left")
d["value"] = (d["mom6_m"] - d["avg"]).astype("float64")
d.loc[~ok, "value"] = np.nan

out = d[["cusip", "date", "value"]].copy()
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
