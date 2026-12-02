import numpy as np
import pandas as pd

cols = ["GVKEY", "LINKPRIM", "datadate", "at", "lt", "ceq", "che", "dlc", "dltt",
        "invt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
acc = pd.concat([a1, a2], ignore_index=True)
acc["GVKEY"] = acc["GVKEY"].astype("int64")

# Collapse duplicate gvkey-datadate rows: prefer primary links, take first non-missing per item
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["_p"] = acc["LINKPRIM"].map(prio).fillna(4)
acc = acc.sort_values(["GVKEY", "datadate", "_p"], kind="mergesort")
items = ["at", "lt", "ceq", "che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
acc = acc.groupby(["GVKEY", "datadate"], as_index=False)[items].first()

# Preferred stock: redemption value, else liquidating value, else carrying value, else 0
pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"])
pref0 = pref.fillna(0.0)
# Total book equity (including preferred)
be_tot = acc["seq"]
be_tot = be_tot.fillna(acc["ceq"] + pref0.where(acc["ceq"].notna()))
be_tot = be_tot.fillna(acc["at"] - acc["lt"] - acc["mib"].fillna(0.0))
be_common = be_tot - pref0
debt_ok = acc["dlc"].notna() | acc["dltt"].notna()
num = (be_tot + acc["dlc"].fillna(0.0) + acc["dltt"].fillna(0.0) + acc["mib"].fillna(0.0)
       - acc["che"].fillna(0.0) - acc["invt"].fillna(0.0))
lev = num / be_common
lev = lev.where((be_common > 0) & debt_ok & be_tot.notna())
dd = pd.to_datetime(acc["datadate"])
acc["lev"] = lev.replace([np.inf, -np.inf], np.nan)
acc["start"] = (dd.dt.year * 12 + dd.dt.month - 1 + 6).astype("int64")
acc = acc[["GVKEY", "start", "lev"]].rename(columns={"GVKEY": "gvkey"})
acc = acc.sort_values("start")

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["m"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link["gvkey"] = link["gvkey"].astype("Int64")

has = link["gvkey"].notna()
sub = link.loc[has, ["m", "gvkey"]].copy()
sub["gvkey"] = sub["gvkey"].astype("int64")
sub["idx"] = sub.index
sub = sub.sort_values("m")
mg = pd.merge_asof(sub, acc.rename(columns={"start": "start_m"}).assign(m=lambda x: x["start_m"]),
                   on="m", by="gvkey", direction="backward")
ok = (mg["m"] - mg["start_m"]) <= 11
mg["val"] = mg["lev"].where(ok)
link["value"] = np.nan
link.loc[mg["idx"].values, "value"] = mg["val"].values

out = link[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out = out.sort_values(["cusip", "date", "value"]).drop_duplicates(["cusip", "date"], keep="first")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
