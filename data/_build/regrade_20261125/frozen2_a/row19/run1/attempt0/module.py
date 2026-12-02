import pandas as pd
import numpy as np
import os

IN = "/inputs/"
cols = ["GVKEY", "LINKPRIM", "datadate", "sale", "ebitda"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a1["src"] = 0
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
a2["src"] = 1
a = pd.concat([a1, a2], ignore_index=True)
a["datadate"] = pd.to_datetime(a["datadate"])
a["complete"] = (a["sale"].notna() & a["ebitda"].notna()).astype(int)
a["prim"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
# one record per gvkey-datadate: prefer complete rows, main file, primary link
a = a.sort_values(["GVKEY", "datadate", "complete", "src", "prim"],
                  ascending=[True, True, False, True, True])
a = a.drop_duplicates(["GVKEY", "datadate"], keep="first")
ebit = a["ebitda"].where(a["ebitda"] != 0)
a["value"] = (a["sale"] - a["ebitda"]) / ebit
a["start"] = a["datadate"].dt.to_period("M").astype("int64") + 6  # first usable month (period ordinal)
a = a[["GVKEY", "datadate", "start", "value"]]

# expand each record over 12 usable months
parts = []
for k in range(12):
    t = a.copy()
    t["mon"] = t["start"] + k
    parts.append(t)
e = pd.concat(parts, ignore_index=True)
# newer fiscal year supersedes older
e = e.sort_values(["GVKEY", "mon", "datadate"]).drop_duplicates(["GVKEY", "mon"], keep="last")
e = e[["GVKEY", "mon", "value"]].rename(columns={"GVKEY": "gvkey"})

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"])
per = link["date"].dt.to_period("M")
link["mon"] = per.astype("int64")
link["date"] = per.dt.to_timestamp("M") if False else (per.dt.to_timestamp() + pd.offsets.MonthEnd(0))
link["gvkey"] = link["gvkey"].astype("Int64")
link = link.drop_duplicates(["cusip", "date"], keep="first")

m = link.merge(e.assign(gvkey=e["gvkey"].astype("Int64")), on=["gvkey", "mon"], how="left")
out = m[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
