import pandas as pd
import numpy as np
import os

cols = ["GVKEY", "LINKPRIM", "datadate", "sale", "ebitda"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
acc = pd.concat([a1, a2], ignore_index=True)
acc["datadate"] = pd.to_datetime(acc["datadate"])
acc = acc.dropna(subset=["datadate"])

# Resolve duplicate GVKEY/datadate rows: prefer rows with both inputs present,
# then primary link markers. Keep a single coherent row.
acc["complete"] = (acc["sale"].notna() & acc["ebitda"].notna()).astype(int)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["pr"] = acc["LINKPRIM"].map(prio).fillna(4)
acc = acc.sort_values(["GVKEY", "datadate", "complete", "pr"],
                      ascending=[True, True, False, True], kind="mergesort")
acc = acc.drop_duplicates(["GVKEY", "datadate"], keep="first")

eb = acc["ebitda"].where(acc["ebitda"] != 0)
acc["ol"] = (acc["sale"] - acc["ebitda"]) / eb
acc["ol"] = acc["ol"].replace([np.inf, -np.inf], np.nan)
acc["first_use"] = acc["datadate"].dt.year * 12 + acc["datadate"].dt.month - 1 + 6
acc = acc[["GVKEY", "first_use", "ol"]].rename(columns={"GVKEY": "gvkey"})
acc["gvkey"] = acc["gvkey"].astype("int64")
acc = acc.sort_values("first_use", kind="mergesort")

lk = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"])
lk["m"] = lk["date"].dt.year * 12 + lk["date"].dt.month - 1
lk["date"] = lk["date"] + pd.offsets.MonthEnd(0)
lk = lk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = lk["gvkey"].notna()
left = lk.loc[has, ["cusip", "date", "gvkey", "m"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("m", kind="mergesort")
acc2 = acc.copy()
acc2["fu"] = acc2["first_use"]
mg = pd.merge_asof(left, acc2, left_on="m", right_on="first_use", by="gvkey",
                   direction="backward")
ok = mg["fu"].notna() & (mg["m"] <= mg["fu"] + 11)
mg["value"] = np.where(ok, mg["ol"], np.nan)

out = lk[["cusip", "date"]].merge(mg[["cusip", "date", "value"]],
                                  on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
