import numpy as np
import pandas as pd

# ---------- link: bond-month -> gvkey ----------
lk = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(lk["date"]).dt.to_period("M")
lk["mi"] = (d.dt.year * 12 + d.dt.month).astype("int64")
lk["date"] = d.dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
lk = lk.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "ebitda"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a1["src"] = 0
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
a2["src"] = 1
a = pd.concat([a1, a2], ignore_index=True)
a["datadate"] = pd.to_datetime(a["datadate"])
# row quality: number of non-missing key inputs, then link primacy, then main file
a["nn"] = a[["dlc", "dltt", "ebitda"]].notna().sum(axis=1)
a["prim"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
a = a.sort_values(["GVKEY", "datadate", "nn", "prim", "src"],
                  ascending=[True, True, False, True, True])
a = a.drop_duplicates(["GVKEY", "datadate"], keep="first")

# gross debt: sum of short- and long-term debt (missing treated as zero if the other exists)
debt = a[["dlc", "dltt"]].sum(axis=1, min_count=1)
eb = a["ebitda"]
ratio = debt / eb
ratio[~(eb > 0)] = np.nan  # non-positive EBITDA -> ratio undefined
a["ratio"] = ratio
a["first_mi"] = (a["datadate"].dt.year * 12 + a["datadate"].dt.month + 6).astype("int64")
a = a[["GVKEY", "first_mi", "datadate", "ratio"]].rename(columns={"GVKEY": "gvkey"})
a = a.sort_values(["first_mi", "gvkey"]).reset_index(drop=True)
# if two fiscal years share the same first usable month, keep latest datadate
a = a.sort_values(["gvkey", "first_mi", "datadate"]).drop_duplicates(["gvkey", "first_mi"], keep="last")
a = a.sort_values("first_mi").reset_index(drop=True)

# ---------- as-of merge ----------
has = lk["gvkey"].notna()
left = lk.loc[has, ["cusip", "date", "mi", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("mi").reset_index()
a["gvkey"] = a["gvkey"].astype("int64")
m = pd.merge_asof(left, a, left_on="mi", right_on="first_mi", by="gvkey", direction="backward")
ok = m["first_mi"].notna() & ((m["mi"] - m["first_mi"]) <= 11)
m["value"] = np.where(ok, m["ratio"], np.nan)
m = m.set_index("index")

lk["value"] = np.nan
lk.loc[m.index, "value"] = m["value"].values

out = lk[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["value"] = out["value"].replace([np.inf, -np.inf], np.nan)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
