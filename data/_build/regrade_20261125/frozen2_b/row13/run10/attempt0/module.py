import pandas as pd, numpy as np, os

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "fce_val", "ff17num"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["fce"] = p["fce_val"].astype("float64")
p = p.drop(columns=["fce_val"])

m = pd.read_parquet("/inputs/supplied_mom6.parquet")
m["cusip"] = m["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(m["date"]).astype("datetime64[ns]")
m["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
m["date"] = m["date"].dt.normalize()
m = m.drop_duplicates(["cusip", "date"])[["cusip", "date", "mom6_m"]]

p["date"] = p["date"].dt.normalize()
p = p.drop_duplicates(["cusip", "date"])
df = p.merge(m, on=["cusip", "date"], how="left")
df["mom"] = df["mom6_m"].astype("float64")

elig = df["mom"].notna() & df["ff17num"].notna() & df["fce"].notna()
df["w"] = np.where(elig, np.maximum(df["fce"], 0) + 1e-12, np.nan)
df["wm"] = df["w"] * df["mom"]
e = df[elig]
g = e.groupby(["date", "ff17num"])
agg = pd.DataFrame({"sw": g["w"].sum(), "swm": g["wm"].sum()}).reset_index()
agg["ind_mean"] = agg["swm"] / agg["sw"]
df = df.merge(agg[["date", "ff17num", "ind_mean"]], on=["date", "ff17num"], how="left")
df["value"] = np.where(elig, df["mom"] - df["ind_mean"], np.nan).astype("float64")

out = df[["cusip", "date", "value"]].copy()
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
