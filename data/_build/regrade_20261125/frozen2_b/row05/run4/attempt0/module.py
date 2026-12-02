import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

# ---------- link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).values.astype("datetime64[M]")
link["ym"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
link["date"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["gvkey"] = link["gvkey"].astype("Int64")
link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

# ---------- annual accounts ----------
cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt", "ebitda"]
main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
main["order"] = np.arange(len(main))
d1["order"] = np.arange(len(d1))
ann = pd.concat([main, d1], ignore_index=True)
ann["datadate"] = pd.to_datetime(ann["datadate"])
ann["prio"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "prio", "datadate", "order"], kind="mergesort")

items = ["dlc", "dltt", "ebitda"]
g = ann.groupby(["GVKEY", "fyear"], sort=False)
comb = g[items].first()
comb["datadate"] = g["datadate"].max()
comb = comb.reset_index()

comb["avail"] = comb["datadate"].dt.year * 12 + comb["datadate"].dt.month - 1 + 6
debt = comb[["dlc", "dltt"]].sum(axis=1, min_count=1)
comb["val"] = np.where(comb["ebitda"] > 0, debt / comb["ebitda"].where(comb["ebitda"] > 0), np.nan)

# expand each record over 12 usable months
parts = []
for k in range(12):
    t = comb[["GVKEY", "fyear", "avail", "val"]].copy()
    t["ym"] = t["avail"] + k
    parts.append(t)
exp = pd.concat(parts, ignore_index=True)
exp = exp.sort_values(["GVKEY", "ym", "avail", "fyear"], ascending=[True, True, False, False])
exp = exp.drop_duplicates(["GVKEY", "ym"], keep="first")
exp = exp[["GVKEY", "ym", "val"]].rename(columns={"GVKEY": "gvkey"})
exp["gvkey"] = exp["gvkey"].astype("Int64")

res = link.merge(exp, on=["gvkey", "ym"], how="left")
res["value"] = res["val"].astype("float64")
res = res[["cusip", "date", "value"]]
res.to_parquet(OUT, index=False)
