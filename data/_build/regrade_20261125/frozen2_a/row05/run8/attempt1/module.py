import os
import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "ebitda"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
acc = pd.concat([a1, a2], ignore_index=True)
# Debt and EBITDA are both in the reporting currency, so the ratio needs no FX conversion.
acc["datadate"] = pd.to_datetime(acc["datadate"])
acc["complete"] = acc[["dlc", "dltt", "ebitda"]].notna().sum(axis=1)
acc["both"] = (acc["ebitda"].notna() & (acc["dlc"].notna() | acc["dltt"].notna())).astype(int)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["prio"] = acc["LINKPRIM"].map(prio).fillna(4)
acc = acc.sort_values(["GVKEY", "datadate", "both", "complete", "prio"],
                      ascending=[True, True, False, False, True])
acc = acc.drop_duplicates(["GVKEY", "datadate"], keep="first")

debt = acc[["dlc", "dltt"]].sum(axis=1, min_count=1)  # gross debt
eb = acc["ebitda"]
ratio = debt / eb
ratio[~(eb > 0)] = np.nan  # a non-positive EBITDA gives an undefined ratio
ratio = ratio.replace([np.inf, -np.inf], np.nan)
acc["ratio"] = ratio

# usable from datadate month + 6, for 12 calendar months
dm = acc["datadate"].dt.year.astype("int64") * 12 + acc["datadate"].dt.month.astype("int64") - 1
acc["m0"] = (dm + 6).astype("int64")
acc = acc[["GVKEY", "m0", "ratio"]].rename(columns={"GVKEY": "gvkey"})
acc["gvkey"] = acc["gvkey"].astype("int64")
acc = acc.sort_values("m0").reset_index(drop=True)

# ---------- bond panel ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"]).dt.as_unit("ns")
link["m"] = (d.dt.year.astype("int64") * 12 + d.dt.month.astype("int64") - 1).astype("int64")
link["date_out"] = (d + pd.offsets.MonthEnd(0)).dt.normalize()
link = link.drop_duplicates(["cusip", "m"], keep="first").reset_index(drop=True)

has = link["gvkey"].notna()
left = link.loc[has, ["cusip", "m", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left["m"] = left["m"].astype("int64")
left["idx"] = left.index.astype("int64")
left = left.sort_values("m").reset_index(drop=True)

merged = pd.merge_asof(left, acc, left_on="m", right_on="m0", by="gvkey",
                       direction="backward")
ok = merged["m"] <= merged["m0"] + 11
merged.loc[~ok, "ratio"] = np.nan

val = pd.Series(np.nan, index=link.index)
val.loc[merged["idx"].values] = merged["ratio"].values

out = pd.DataFrame({
    "cusip": link["cusip"].astype(str),
    "date": link["date_out"].astype("datetime64[ns]"),
    "value": val.astype("float64").values,
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
