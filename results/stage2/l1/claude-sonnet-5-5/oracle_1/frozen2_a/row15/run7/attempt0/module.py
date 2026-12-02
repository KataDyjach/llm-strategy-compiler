import numpy as np
import pandas as pd

cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "che", "dlc", "dltt", "invt",
        "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
items = ["at", "ceq", "che", "dlc", "dltt", "invt", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]

a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a1["src"] = 0
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
a2["src"] = 1
# Leverage is a ratio of items in one currency, so the reporting currency cancels and no FX is needed.
a = pd.concat([a1, a2], ignore_index=True)
a["prio"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
a = a.sort_values(["GVKEY", "datadate", "src", "prio"], kind="mergesort")
# Coalesce duplicate rows per (gvkey, datadate): first non-missing value by priority
a = a.groupby(["GVKEY", "datadate"], as_index=False, sort=False)[items].first()

# Book equity and leverage
pref = a["pstkrv"].fillna(a["pstkl"]).fillna(a["pstk"]).fillna(0.0)
be = a["seq"]
be = be.fillna(a["ceq"] + pref)
be = be.fillna(a["at"] - a["lt"] - a["mib"].fillna(0.0))
be_ex = be - pref
debt = a["dlc"].fillna(0.0) + a["dltt"].fillna(0.0)
debt = debt.where(a["dlc"].notna() | a["dltt"].notna())
num = be + debt + a["mib"].fillna(0.0) - a["che"] - a["invt"].fillna(0.0)
lev = num / be_ex
lev = lev.where(be_ex > 0)
a["lev"] = lev.replace([np.inf, -np.inf], np.nan)

a["dd"] = pd.to_datetime(a["datadate"])
a["first"] = a["dd"].dt.to_period("M") + 6
a = a[["GVKEY", "dd", "first", "lev"]]

# Expand each record over its 12 usable months
parts = []
for k in range(12):
    t = a.copy()
    t["pm"] = t["first"] + k
    parts.append(t)
e = pd.concat(parts, ignore_index=True)
e = e.sort_values(["GVKEY", "pm", "dd"], kind="mergesort")
e = e.drop_duplicates(["GVKEY", "pm"], keep="last")  # latest fiscal year available
e = e[["GVKEY", "pm", "lev"]]

lk = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"]).astype("datetime64[ns]")
lk["pm"] = lk["date"].dt.to_period("M")
lk["GVKEY"] = lk["gvkey"].astype("Int64")
lk["mend"] = (lk["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")

m = lk.merge(e.assign(GVKEY=e["GVKEY"].astype("Int64")), on=["GVKEY", "pm"], how="left")
out = pd.DataFrame({"cusip": m["cusip"].astype(str), "date": m["mend"],
                    "value": m["lev"].astype("float64")})
out = out.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
