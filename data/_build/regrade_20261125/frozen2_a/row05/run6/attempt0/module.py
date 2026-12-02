import numpy as np
import pandas as pd

# ---------- bond-month link ----------
link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["m"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype("int64")
link["date"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["gvkey"] = link["gvkey"].astype("Int64")

# ---------- annual accounts (USD + CAD; ratio is currency-free) ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "ebitda"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
A = pd.concat([a1, a2], ignore_index=True)
A["datadate"] = pd.to_datetime(A["datadate"])
A["GVKEY"] = A["GVKEY"].astype("int64")

# resolve duplicate GVKEY-datadate rows: most complete row, then primary-link priority
A["ncomp"] = A[["dlc", "dltt", "ebitda"]].notna().sum(axis=1)
# a usable row needs EBITDA and at least one debt item
A["ok"] = (A["ebitda"].notna() & (A["dlc"].notna() | A["dltt"].notna())).astype(int)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
A["prio"] = A["LINKPRIM"].map(prio).fillna(4)
A = A.sort_values(["GVKEY", "datadate", "ok", "ncomp", "prio"],
                  ascending=[True, True, False, False, True])
A = A.drop_duplicates(["GVKEY", "datadate"], keep="first")

debt = A[["dlc", "dltt"]].sum(axis=1, min_count=1)
eb = A["ebitda"]
ratio = debt / eb
ratio = ratio.where(eb > 0)  # non-positive EBITDA: ratio undefined
ratio = ratio.replace([np.inf, -np.inf], np.nan)
A["ratio"] = ratio

idx = (A["datadate"].dt.year * 12 + A["datadate"].dt.month - 1).astype("int64")
A["start"] = idx + 6      # first usable month
A["end"] = idx + 17       # last usable month (12 calendar months)
A = A.sort_values(["GVKEY", "start", "datadate"])
A = A.drop_duplicates(["GVKEY", "start"], keep="last")
R = A[["GVKEY", "start", "end", "ratio"]].rename(columns={"GVKEY": "gvkey"})
R["gvkey"] = R["gvkey"].astype("int64")
R = R.sort_values("start").reset_index(drop=True)

# ---------- merge: latest accounts usable at each observation month ----------
has = link["gvkey"].notna()
L = link.loc[has, ["cusip", "date", "m", "gvkey"]].copy()
L["gvkey"] = L["gvkey"].astype("int64")
L = L.reset_index(drop=True)
L["_row"] = np.arange(len(L))
L = L.sort_values("m")
M = pd.merge_asof(L, R, left_on="m", right_on="start", by="gvkey", direction="backward")
M = M.sort_values("_row")
val = M["ratio"].where(M["m"] <= M["end"])

out_linked = pd.DataFrame({"cusip": M["cusip"].values, "date": M["date"].values,
                           "value": val.values.astype("float64")})
out_unlinked = link.loc[~has, ["cusip", "date"]].copy()
out_unlinked["value"] = np.nan
out = pd.concat([out_linked, out_unlinked], ignore_index=True)
out = out.drop_duplicates(["cusip", "date"], keep="first")
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
