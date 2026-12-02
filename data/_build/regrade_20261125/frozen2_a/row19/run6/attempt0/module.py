import numpy as np
import pandas as pd

# ---- link: bond-month -> gvkey ----
link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
# link date is first of month -> calendar month; output month end
link["mend"] = link["date"] + pd.offsets.MonthEnd(0)
link["per"] = link["mend"].dt.year * 12 + link["mend"].dt.month - 1  # month ordinal

# ---- annual accounts ----
cols = ["GVKEY", "LINKPRIM", "datadate", "sale", "ebitda"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
a = pd.concat([a1, a2], ignore_index=True)
a["datadate"] = pd.to_datetime(a["datadate"])
a = a.rename(columns={"GVKEY": "gvkey"})
# resolve duplicate gvkey-datadate rows: prefer complete sale/ebitda, then primary links
a["complete"] = (a["sale"].notna() & a["ebitda"].notna()).astype(int)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
a["lp"] = a["LINKPRIM"].map(prio).fillna(4)
a = a.sort_values(["gvkey", "datadate", "complete", "lp"],
                  ascending=[True, True, False, True])
a = a.drop_duplicates(["gvkey", "datadate"], keep="first")

# usable window: first usable month = fiscal year-end month + 6, lasts 12 months
a["ye"] = a["datadate"].dt.year * 12 + a["datadate"].dt.month - 1
a["start"] = a["ye"] + 6
a["end"] = a["start"] + 11
e = a["ebitda"]
a["ol"] = np.where(e > 0, (a["sale"] - e) / e.where(e > 0), np.nan)
a = a[["gvkey", "start", "end", "ol"]].sort_values("start").reset_index(drop=True)

# ---- as-of match: latest usable fiscal year at each observation month ----
l = link[link["gvkey"].notna()][["cusip", "mend", "per", "gvkey"]].copy()
l["gvkey"] = l["gvkey"].astype("int64")
l["per"] = l["per"].astype("int64")
l = l.sort_values("per").reset_index(drop=True)
m = pd.merge_asof(l, a, left_on="per", right_on="start", by="gvkey",
                  direction="backward")
m.loc[m["per"] > m["end"], "ol"] = np.nan   # expired: no eligible record
m = m[["cusip", "mend", "ol"]]

out = link[["cusip", "mend"]].merge(m, on=["cusip", "mend"], how="left")
out = out.rename(columns={"mend": "date", "ol": "value"})
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"], keep="first")
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
