import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond-month link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["date"] = d + pd.offsets.MonthEnd(0)          # month-start -> calendar month end
link["midx"] = link["date"].dt.year * 12 + link["date"].dt.month
link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

# ---------- annual accounts (USD + CAD; ratio is currency-free) ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "ebitda"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
a1["src"] = 0
a2["src"] = 1
ann = pd.concat([a1, a2], ignore_index=True)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["pr"] = ann["LINKPRIM"].map(prio).fillna(4)
ann = ann.sort_values(["GVKEY", "datadate", "src", "pr"], kind="mergesort")
# one record per firm-year-end: first non-missing value of each item (primary link first)
ann = ann.groupby(["GVKEY", "datadate"], as_index=False)[["dlc", "dltt", "ebitda"]].first()

dd = pd.to_datetime(ann["datadate"])
ann["start"] = dd.dt.year * 12 + dd.dt.month + 6      # first usable month
debt = ann[["dlc", "dltt"]].sum(axis=1, min_count=1)  # gross debt
eb = ann["ebitda"]
ann["ratio"] = np.where(eb > 0, debt / eb.where(eb > 0), np.nan)  # non-positive EBITDA -> undefined
ann = ann[["GVKEY", "start", "ratio"]].rename(columns={"GVKEY": "gvkey"})
ann = ann.sort_values("start").reset_index(drop=True)
ann["gvkey"] = ann["gvkey"].astype("int64")

# ---------- as-of match: latest fiscal year usable at obs month ----------
lk = link[link["gvkey"].notna()].copy()
lk["gvkey"] = lk["gvkey"].astype("int64")
lk = lk.sort_values("midx")
m = pd.merge_asof(lk, ann, left_on="midx", right_on="start", by="gvkey",
                  direction="backward")
ok = (m["midx"] - m["start"]) <= 11   # usable 12 calendar months incl. first usable month
m["value"] = np.where(ok, m["ratio"], np.nan)

out = link[["cusip", "date"]].merge(m[["cusip", "date", "value"]],
                                    on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
