import pandas as pd
import numpy as np
import os

IN = "/inputs/"
cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt", "ebitda"]

main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)

# D1 history for D1 gvkeys, main history for everyone else
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
ann = pd.concat([main, d1], ignore_index=True)
ann["ord"] = np.arange(len(ann))
ann["datadate"] = pd.to_datetime(ann["datadate"])
ann["pri"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["pri", "datadate", "ord"], kind="mergesort")

g = ann.groupby(["GVKEY", "fyear"], sort=False)
items = g[["dlc", "dltt", "ebitda"]].first()   # first observed value per item
items["datadate"] = g["datadate"].max()
items = items.reset_index()

debt = items[["dlc", "dltt"]].sum(axis=1, min_count=1)
eb = items["ebitda"]
items["value"] = np.where(eb > 0, debt / eb.where(eb > 0), np.nan)

items["per"] = items["datadate"].dt.to_period("M")
items["start"] = items["per"] + 6

# expand each fiscal-year record over 12 usable months
rep = items.loc[items.index.repeat(12), ["GVKEY", "fyear", "datadate", "value", "start"]].copy()
k = np.tile(np.arange(12), len(items))
rep["per"] = rep["start"] + pd.Series(k, index=rep.index).values if False else [
    p + int(i) for p, i in zip(rep["start"], k)
]
rep = rep.sort_values(["GVKEY", "per", "datadate", "fyear"])
rep = rep.drop_duplicates(["GVKEY", "per"], keep="last")  # latest availability, tie -> later fyear
rep = rep[["GVKEY", "per", "value"]]

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["per"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["GVKEY"] = link["gvkey"].astype("Int64")
rep["GVKEY"] = rep["GVKEY"].astype("Int64")

out = link.merge(rep, on=["GVKEY", "per"], how="left")
out["date"] = out["per"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out = out[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"], keep="first")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
