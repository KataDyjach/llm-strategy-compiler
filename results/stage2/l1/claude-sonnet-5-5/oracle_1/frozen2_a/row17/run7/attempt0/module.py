import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- link / observations ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).dt.as_unit("ns")
link["me"] = link["date"] + pd.offsets.MonthEnd(0)
link["mi"] = (link["me"].dt.year * 12 + link["me"].dt.month - 1).astype("int64")
link["gvkey"] = link["gvkey"].astype("Int64")
link = link.drop_duplicates(["cusip", "me"]).reset_index(drop=True)

# ---------- quarterly data ----------
cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq"]
q = pd.concat([
    pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols),
    pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols),
], ignore_index=True)
q["datadate"] = pd.to_datetime(q["datadate"])
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q.sort_values(["GVKEY", "datadate"], kind="mergesort")
# duplicates: first non-missing value per field
q = q.groupby(["GVKEY", "datadate"], as_index=False).first()
# one row per fiscal quarter position (keep latest datadate)
q = q.dropna(subset=["fyearq", "fqtr"])
q = q.sort_values(["GVKEY", "fyearq", "fqtr", "datadate"], kind="mergesort")
q = q.drop_duplicates(["GVKEY", "fyearq", "fqtr"], keep="last")
q["pos"] = (q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64"))
q["ratio"] = np.where(q["atq"] > 0, q["saleq"] / q["atq"], np.nan)

gv_set = set(link["gvkey"].dropna().astype("int64").unique())
q = q[q["GVKEY"].isin(gv_set)].copy()

# rolling std over up to 80 fiscal-quarter positions, min 10 observations
q = q.sort_values(["GVKEY", "pos"], kind="mergesort").reset_index(drop=True)
vol = np.full(len(q), np.nan)
gk = q["GVKEY"].values
pos = q["pos"].values
ratio = q["ratio"].values
bounds = np.flatnonzero(np.r_[True, gk[1:] != gk[:-1], True])
for a, b in zip(bounds[:-1], bounds[1:]):
    p = pos[a:b]
    lo = p.min()
    arr = np.full(p.max() - lo + 1, np.nan)
    arr[p - lo] = ratio[a:b]
    s = pd.Series(arr).rolling(80, min_periods=10).std()
    vol[a:b] = s.values[p - lo]
q["vol"] = vol

# usability
dmi = (q["datadate"].dt.year * 12 + q["datadate"].dt.month - 1).astype("int64")
ok = q["rdq"].notna() & (q["rdq"] >= q["datadate"])
rmi = (q["rdq"].dt.year * 12 + q["rdq"].dt.month - 1)
q["dmi"] = dmi
q["m0"] = np.where(ok, rmi, dmi + 4).astype("int64")

qq = q[["GVKEY", "dmi", "m0", "vol"]].drop_duplicates(["GVKEY", "dmi"], keep="last")
qq = qq.sort_values(["GVKEY", "m0", "dmi"], kind="mergesort")
qq["cm"] = qq.groupby("GVKEY")["dmi"].cummax()
cmap = qq.drop_duplicates(["GVKEY", "m0"], keep="last")[["GVKEY", "m0", "cm"]]
cmap = cmap.sort_values("m0", kind="mergesort")

obs = link.dropna(subset=["gvkey"])[["gvkey", "mi"]].drop_duplicates()
obs["gvkey"] = obs["gvkey"].astype("int64")
obs = obs.sort_values("mi", kind="mergesort")
m = pd.merge_asof(obs, cmap.rename(columns={"GVKEY": "gvkey"}),
                  left_on="mi", right_on="m0", by="gvkey",
                  direction="backward")
m = m.drop(columns=["m0"])
info = qq[["GVKEY", "dmi", "m0", "vol"]].rename(columns={"GVKEY": "gvkey", "dmi": "cm"})
m = m.merge(info, on=["gvkey", "cm"], how="left")
m["value"] = np.where(m["cm"].notna() & ((m["mi"] - m["m0"]) <= 5), m["vol"], np.nan)
m = m[["gvkey", "mi", "value"]]

res = link.copy()
res["gvkey"] = res["gvkey"].astype("Int64")
res["gk"] = res["gvkey"].astype("float64")
m2 = m.rename(columns={"gvkey": "gk"})
m2["gk"] = m2["gk"].astype("float64")
res = res.merge(m2, on=["gk", "mi"], how="left")
out = pd.DataFrame({
    "cusip": res["cusip"].astype(str),
    "date": pd.to_datetime(res["me"]).astype("datetime64[ns]"),
    "value": res["value"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
