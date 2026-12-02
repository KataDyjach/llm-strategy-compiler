import numpy as np
import pandas as pd
import os

cols = ["GVKEY", "LINKPRIM", "datadate", "sale", "ebitda"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
acc = pd.concat([a1, a2], ignore_index=True)
acc["gvkey"] = acc["GVKEY"].astype("int64")
acc["dd"] = pd.to_datetime(acc["datadate"])
acc = acc.dropna(subset=["dd"])
# duplicate handling: prefer rows with both sale and ebitda, then primary link
acc["complete"] = (acc["sale"].notna() & acc["ebitda"].notna()).astype(int)
prim = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["pr"] = acc["LINKPRIM"].map(prim).fillna(4)
acc = acc.sort_values(["gvkey", "dd", "complete", "pr"], ascending=[True, True, False, True])
acc = acc.drop_duplicates(["gvkey", "dd"], keep="first")

# usable from year-end month + 6, for 12 calendar months
acc["start"] = acc["dd"].dt.year * 12 + acc["dd"].dt.month - 1 + 6
acc = acc[["gvkey", "start", "sale", "ebitda"]].sort_values("start").reset_index(drop=True)

lk = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"])
lk["p"] = lk["date"].dt.year * 12 + lk["date"].dt.month - 1
lk["date"] = lk["date"] + pd.offsets.MonthEnd(0)
lk = lk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = lk["gvkey"].notna()
left = lk.loc[has, ["cusip", "date", "p", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left["idx"] = left.index
left = left.sort_values("p")
m = pd.merge_asof(left, acc, left_on="p", right_on="start", by="gvkey", direction="backward")
ok = (m["p"] - m["start"]) <= 11
eb = m["ebitda"].where(ok)
sa = m["sale"].where(ok)
val = (sa - eb) / eb
val = val.where(eb > 0)
val = val.replace([np.inf, -np.inf], np.nan)
m["value"] = val.astype("float64")

out = lk[["cusip", "date"]].copy()
out["value"] = np.nan
out.loc[m["idx"].values, "value"] = m["value"].values
out["value"] = out["value"].astype("float64")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
