import numpy as np
import pandas as pd

cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "ebitda"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
ann = pd.concat([a1, a2], ignore_index=True)
ann["gvkey"] = ann["GVKEY"].astype("int64")
ann["period"] = pd.to_datetime(ann["datadate"]).dt.to_period("M")
ann["pnum"] = ann["period"].dt.year * 12 + ann["period"].dt.month

# Resolve duplicate GVKEY/datadate rows: prefer complete rows, then primary links.
ann["nn"] = ann[["dlc", "dltt", "ebitda"]].notna().sum(axis=1)
rank = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["lr"] = ann["LINKPRIM"].map(rank).fillna(9)
ann = ann.sort_values(["gvkey", "pnum", "nn", "lr"], ascending=[True, True, False, True])
ann = ann.drop_duplicates(["gvkey", "pnum"], keep="first")

# Gross debt = dlc + dltt (a missing component counts as 0 if the other exists).
debt = ann[["dlc", "dltt"]].sum(axis=1, min_count=1)
eb = ann["ebitda"]
val = debt / eb
val[~(eb > 0)] = np.nan  # undefined for non-positive or missing EBITDA
val = val.replace([np.inf, -np.inf], np.nan)
acc = pd.DataFrame({"gvkey": ann["gvkey"].values, "pnum": ann["pnum"].values,
                    "v": val.values})

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
per = link["date"].dt.to_period("M")
link["tnum"] = (per.dt.year * 12 + per.dt.month).astype("int64")
link["date"] = per.dt.to_timestamp("M")
link["gv"] = link["gvkey"].astype("float64")  # NaN where missing

# Newest usable record: datadate month in [t-17, t-6]; the smallest lag wins.
out = np.full(len(link), np.nan)
found = np.zeros(len(link), dtype=bool)
valid = link["gv"].notna().values
base = pd.DataFrame({"gv": link["gv"].values, "tnum": link["tnum"].values})
acc2 = acc.copy()
acc2["gv"] = acc2["gvkey"].astype("float64")
for k in range(6, 18):
    q = base.copy()
    q["pnum"] = q["tnum"] - k
    m = q.merge(acc2[["gv", "pnum", "v"]], on=["gv", "pnum"], how="left", sort=False)
    # merge preserves left order for how="left"
    has = m["v"].notna().values
    # a record exists even if v is NaN: check existence separately
    ex = q.merge(acc2[["gv", "pnum"]].assign(e=1), on=["gv", "pnum"], how="left")["e"].notna().values
    take = ex & ~found & valid
    out[take] = m["v"].values[take]
    found |= take

res = pd.DataFrame({"cusip": link["cusip"].values,
                    "date": link["date"].values,
                    "value": out.astype("float64")})
res = res.drop_duplicates(["cusip", "date"], keep="first")
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
