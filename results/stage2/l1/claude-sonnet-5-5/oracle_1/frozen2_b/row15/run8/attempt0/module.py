import numpy as np
import pandas as pd
import os

IN = "/inputs/"
items = ["at", "ceq", "che", "cogs", "dlc", "dltt", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq", "xt"]
cols = ["GVKEY", "datadate", "fyear"] + items

main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)

main["_ord"] = np.arange(len(main))
d1["_ord"] = np.arange(len(d1))

# D1 history replaces main history for any GVKEY present in D1
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
ann = pd.concat([main, d1], ignore_index=True)
ann["datadate"] = pd.to_datetime(ann["datadate"])

# priority: observed cogs first, then observed xt, then other
ann["_pri"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "_pri", "datadate", "_ord"], kind="mergesort")

g = ann.groupby(["GVKEY", "fyear"], sort=False)
comb = g[items].first()  # first non-null per item
comb["datadate"] = g["datadate"].max()
comb = comb.reset_index()

# availability month index: year end month + 6
comb["avail"] = comb["datadate"].dt.year * 12 + comb["datadate"].dt.month - 1 + 6

# book leverage
pref = comb["pstkrv"].fillna(comb["pstkl"]).fillna(comb["pstk"]).fillna(0.0)
be_inc = comb["seq"].copy()
be_inc = be_inc.fillna(comb["ceq"] + pref)
be_inc = be_inc.fillna(comb["at"] - comb["lt"])
be_exc = (comb["seq"] - pref)
be_exc = be_exc.fillna(comb["ceq"])
be_exc = be_exc.fillna(comb["at"] - comb["lt"] - pref)
debt = comb["dlc"].fillna(0.0) + comb["dltt"].fillna(0.0)
debt = debt.where(comb["dlc"].notna() | comb["dltt"].notna())
mib = comb["mib"].fillna(0.0)
inv = comb["invt"].fillna(0.0)
num = be_inc + debt + mib - comb["che"] - inv
lev = num / be_exc
lev = lev.where(be_exc > 0)
comb["lev"] = lev.replace([np.inf, -np.inf], np.nan)

# expand each record to its 12 usable months
rec = comb[["GVKEY", "fyear", "avail", "lev"]]
parts = []
for k in range(12):
    t = rec.copy()
    t["idx"] = t["avail"] + k
    parts.append(t)
exp = pd.concat(parts, ignore_index=True)
exp = exp.sort_values(["GVKEY", "idx", "avail", "fyear"])
exp = exp.drop_duplicates(["GVKEY", "idx"], keep="last")
exp = exp[["GVKEY", "idx", "lev"]]

# link
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["idx"] = d.dt.year * 12 + d.dt.month - 1
link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["gvkey"] = link["gvkey"].astype("Int64")
link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = link["gvkey"].notna()
left = link.loc[has, ["cusip", "date", "idx", "gvkey"]].copy()
left["GVKEY"] = left["gvkey"].astype("int64")
m = left.merge(exp, on=["GVKEY", "idx"], how="left")

link["value"] = np.nan
vals = pd.Series(m["lev"].values, index=left.index) if len(m) == len(left) else None
# merge with how="left" on unique (GVKEY, idx) preserves row order and length
link.loc[has, "value"] = m["lev"].values

out = link[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
