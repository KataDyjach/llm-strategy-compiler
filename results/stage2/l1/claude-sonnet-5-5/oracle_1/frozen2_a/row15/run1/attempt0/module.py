import numpy as np
import pandas as pd

cols = ["GVKEY", "LINKPRIM", "datadate", "at", "lt", "ceq", "seq", "che", "invt",
        "dlc", "dltt", "mib", "pstk", "pstkl", "pstkrv"]

parts = []
for f in ["ccm_annual.parquet", "ccm_annual_d1.parquet"]:
    d = pd.read_parquet("/inputs/" + f, columns=cols)
    parts.append(d)
a = pd.concat(parts, ignore_index=True)
a["pri"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
a = a.sort_values(["GVKEY", "datadate", "pri"], kind="mergesort")
val_cols = ["at", "lt", "ceq", "seq", "che", "invt", "dlc", "dltt", "mib", "pstk", "pstkl", "pstkrv"]
# consolidate duplicates: first non-missing value by link priority
a = a.groupby(["GVKEY", "datadate"], as_index=False, sort=True)[val_cols].first()

pref = a["pstkrv"].fillna(a["pstkl"]).fillna(a["pstk"])
pref0 = pref.fillna(0.0)
mib0 = a["mib"].fillna(0.0)
be_total = a["seq"]
be_total = be_total.fillna(a["ceq"] + pref0.where(a["ceq"].notna()))
be_total = be_total.fillna(a["at"] - a["lt"] - mib0)
common = be_total - pref0
debt_any = a["dlc"].notna() | a["dltt"].notna()
debt = (a["dlc"].fillna(0.0) + a["dltt"].fillna(0.0)).where(debt_any)
num = be_total + debt + mib0 - a["che"] - a["invt"].fillna(0.0)
lev = num / common
lev = lev.where(common > 0)
lev = lev.replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(a["datadate"])
acc = pd.DataFrame({
    "gvkey": a["GVKEY"].astype("int64"),
    "start": (dd.dt.year * 12 + dd.dt.month - 1 + 6).astype("int64"),
    "lev": lev.astype(float),
})
acc = acc.sort_values(["start", "gvkey"]).reset_index(drop=True)

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "date"]).reset_index(drop=True)
link["obs"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype("int64")
link["date"] = link["date"] + pd.offsets.MonthEnd(0)

has = link["gvkey"].notna()
left = link.loc[has, ["cusip", "date", "obs"]].copy()
left["gvkey"] = link.loc[has, "gvkey"].astype("int64").values
left = left.sort_values("obs")
m = pd.merge_asof(left, acc, left_on="obs", right_on="start", by="gvkey",
                  direction="backward", allow_exact_matches=True)
ok = m["start"].notna() & (m["obs"] <= m["start"] + 11)
m["value"] = m["lev"].where(ok)

out = link[["cusip", "date"]].merge(m[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
