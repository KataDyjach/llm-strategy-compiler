import numpy as np
import pandas as pd

D = "/inputs/"
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "che", "dlc", "dltt", "invt",
        "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
a1 = pd.read_parquet(D + "ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet(D + "ccm_annual_d1.parquet", columns=cols)
acc = pd.concat([a1, a2], ignore_index=True)
items = ["at", "ceq", "che", "dlc", "dltt", "invt", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
acc["nn"] = acc[items].notna().sum(axis=1)
acc["prio"] = acc["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
acc = acc.sort_values(["GVKEY", "datadate", "nn", "prio"], ascending=[True, True, False, True])
acc = acc.groupby(["GVKEY", "datadate"], as_index=False)[items].first()

pref = acc["pstkrv"].copy()
pref = pref.fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
be = acc["seq"].copy()
be = be.fillna(acc["ceq"] + pref)
be = be.fillna(acc["at"] - acc["lt"] - acc["mib"].fillna(0.0))
common = be - pref
debt_ok = acc["dlc"].notna() | acc["dltt"].notna()
debt = acc["dlc"].fillna(0.0) + acc["dltt"].fillna(0.0)
num = be + debt + acc["mib"].fillna(0.0) - acc["che"] - acc["invt"].fillna(0.0)
lev = num / common
lev[(common <= 0) | ~debt_ok | acc["che"].isna() | common.isna()] = np.nan
lev = lev.replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(acc["datadate"])
acc["start"] = (dd.dt.year * 12 + dd.dt.month - 1 + 6).astype("int64")
acc["lev"] = lev
acc["dd"] = dd
acc = acc.rename(columns={"GVKEY": "gvkey"})
acc = acc[["gvkey", "start", "dd", "lev"]].sort_values(["gvkey", "start", "dd"])
acc = acc.drop_duplicates(["gvkey", "start"], keep="last")
acc = acc.sort_values("start").reset_index(drop=True)

lk = pd.read_parquet(D + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(lk["date"])
lk["idx"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
lk["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
lk = lk.drop_duplicates(["cusip", "idx"], keep="first").reset_index(drop=True)

pairs = lk.loc[lk["gvkey"].notna(), ["gvkey", "idx"]].drop_duplicates()
pairs["gvkey"] = pairs["gvkey"].astype("int64")
pairs = pairs.sort_values("idx").reset_index(drop=True)
m = pd.merge_asof(pairs, acc, left_on="idx", right_on="start", by="gvkey",
                  direction="backward")
m["value"] = np.where(m["start"].notna() & (m["idx"] <= m["start"] + 11), m["lev"], np.nan)
m = m[["gvkey", "idx", "value"]]

lk["gv"] = lk["gvkey"].astype("float64")
lk2 = lk.copy()
lk2["gvkey"] = lk2["gv"].astype("Int64")
m["gvkey"] = m["gvkey"].astype("Int64")
out = lk2.merge(m, on=["gvkey", "idx"], how="left")
res = out[["cusip", "date", "value"]].copy()
res["value"] = res["value"].astype("float64")
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
