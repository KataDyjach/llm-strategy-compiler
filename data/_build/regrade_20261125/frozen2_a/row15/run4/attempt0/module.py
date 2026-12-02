import numpy as np
import pandas as pd

cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "che", "dlc", "dltt", "invt",
        "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
# leverage is a ratio of same-currency items, so CAD rows need no conversion
a = pd.concat([a1, a2], ignore_index=True)
a["GVKEY"] = a["GVKEY"].astype("int64")
num = ["at", "ceq", "che", "dlc", "dltt", "invt", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
a["nn"] = a[num].notna().sum(axis=1)
a["pri"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
a = a.sort_values(["GVKEY", "datadate", "nn", "pri"], ascending=[True, True, False, True])
# coalesce conflicting duplicate rows: first non-missing in priority order
a = a.groupby(["GVKEY", "datadate"], as_index=False)[num].first()

dd = pd.to_datetime(a["datadate"])
a["usable"] = dd.dt.year * 12 + dd.dt.month - 1 + 6

pref = a["pstkrv"].fillna(a["pstkl"]).fillna(a["pstk"])
be = a["seq"]
be = be.fillna(a["ceq"] + pref.fillna(0).where(a["ceq"].notna()))
be = be.fillna(a["at"] - a["lt"] - a["mib"].fillna(0))
pref0 = pref.fillna(0)
be_common = be - pref0
debt_ok = a["dlc"].notna() | a["dltt"].notna()
numer = (be + a["dlc"].fillna(0) + a["dltt"].fillna(0) + a["mib"].fillna(0)
         - a["che"] - a["invt"].fillna(0))
lev = numer / be_common
lev = lev.where(debt_ok & a["che"].notna() & (be_common > 0))
lev = lev.replace([np.inf, -np.inf], np.nan)
a["lev"] = lev
acc = a[["GVKEY", "usable", "lev"]].sort_values("usable").reset_index(drop=True)

lk = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(lk["date"])
lk["obs"] = d.dt.year * 12 + d.dt.month - 1
lk["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
lk = lk.drop_duplicates(["cusip", "date"]).reset_index(drop=True)
lk["gvkey"] = lk["gvkey"].astype("Int64")

has = lk["gvkey"].notna()
left = lk.loc[has, ["cusip", "date", "obs", "gvkey"]].copy()
left["GVKEY"] = left["gvkey"].astype("int64")
left = left.sort_values("obs")
m = pd.merge_asof(left, acc, left_on="obs", right_on="usable", by="GVKEY", direction="backward")
ok = (m["obs"] <= m["usable"] + 11)
m["value"] = m["lev"].where(ok)

out = lk[["cusip", "date"]].merge(m[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
