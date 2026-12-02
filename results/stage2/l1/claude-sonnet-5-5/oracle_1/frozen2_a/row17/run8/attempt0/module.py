import pandas as pd, numpy as np

# ---------- quarterly data ----------
cols = ["GVKEY", "datadate", "rdq", "atq", "saleq"]
q = pd.concat([pd.read_parquet("/inputs/ccm_quarterly.parquet", columns=cols),
               pd.read_parquet("/inputs/ccm_quarterly_d1.parquet", columns=cols)],
              ignore_index=True)
q["gvkey"] = q["GVKEY"].astype("int64")
q["dd"] = pd.to_datetime(q["datadate"], errors="coerce")
q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q[q["dd"].notna()].copy()
q["ratio"] = np.where(q["atq"].notna() & (q["atq"] > 0) & q["saleq"].notna(),
                      q["saleq"] / q["atq"], np.nan)
q["has"] = q["ratio"].notna()
q = q.sort_values(["gvkey", "dd", "has", "rd"], ascending=[True, True, False, True])
q = q.drop_duplicates(["gvkey", "dd"], keep="first")

q["qi"] = q["dd"].dt.year * 4 + (q["dd"].dt.month - 1) // 3
q = q.sort_values(["gvkey", "qi", "dd"]).drop_duplicates(["gvkey", "qi"], keep="last")

ddm = q["dd"].dt.year * 12 + q["dd"].dt.month - 1
rdm = q["rd"].dt.year * 12 + q["rd"].dt.month - 1
ok = q["rd"].notna() & (q["rd"] >= q["dd"])
q["um"] = np.where(ok, rdm, ddm + 4).astype("int64")

# ---------- rolling std per gvkey ----------
q = q.sort_values(["gvkey", "qi"]).reset_index(drop=True)
std = np.full(len(q), np.nan)
gv = q["gvkey"].values
qi = q["qi"].values
rt = q["ratio"].values
bounds = np.flatnonzero(np.r_[True, gv[1:] != gv[:-1], True])
for a, b in zip(bounds[:-1], bounds[1:]):
    qq = qi[a:b]
    n = qq[-1] - qq[0] + 1
    arr = np.full(n, np.nan)
    arr[qq - qq[0]] = rt[a:b]
    r = pd.Series(arr).rolling(80, min_periods=10).std().values
    std[a:b] = r[qq - qq[0]]
q["std"] = std

# ---------- link ----------
lk = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"]) + pd.offsets.MonthEnd(0)
lk = lk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)
lk["m"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")

# newest usable quarter per gvkey: cummax of qi ordered by usable month
r = q[["gvkey", "um", "qi"]].sort_values(["gvkey", "um"])
r["best"] = r.groupby("gvkey")["qi"].cummax()
r = r.groupby(["gvkey", "um"], as_index=False)["best"].max()
r = r.sort_values("um")

left = lk[lk["gvkey"].notna()][["cusip", "date", "gvkey", "m"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("m")
mg = pd.merge_asof(left, r, left_on="m", right_on="um", by="gvkey", direction="backward")
mg = mg.merge(q[["gvkey", "qi", "um", "std"]].rename(columns={"qi": "best", "um": "um2"}),
              on=["gvkey", "best"], how="left")
valid = mg["um2"].notna() & (mg["m"] <= mg["um2"] + 5)
mg["value"] = np.where(valid, mg["std"], np.nan)

out = lk[["cusip", "date"]].merge(mg[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
