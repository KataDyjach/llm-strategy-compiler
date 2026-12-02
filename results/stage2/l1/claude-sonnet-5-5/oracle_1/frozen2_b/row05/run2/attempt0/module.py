import pandas as pd
import numpy as np

INP = "/inputs/"
cols = ["GVKEY", "fyear", "datadate", "cogs", "xt", "dlc", "dltt", "ebitda"]


def combine(df):
    df = df[cols].copy()
    df["_ord"] = np.arange(len(df))
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "datadate", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["dlc", "dltt", "ebitda"]].first()  # first observed value per item
    out["datadate"] = g["datadate"].max()
    return out.reset_index()


main = pd.read_parquet(INP + "ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=cols)
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
acc = pd.concat([combine(main), combine(d1)], ignore_index=True)

acc["datadate"] = pd.to_datetime(acc["datadate"])
dlc, dltt = acc["dlc"], acc["dltt"]
debt = dlc.fillna(0) + dltt.fillna(0)
debt[dlc.isna() & dltt.isna()] = np.nan
eb = acc["ebitda"]
acc["ratio"] = np.where(eb > 0, debt / eb.where(eb > 0), np.nan)
acc["avail"] = acc["datadate"].dt.to_period("M") + 6
acc = acc[["GVKEY", "fyear", "avail", "ratio"]]

# expand each record to 12 usable months
parts = []
for k in range(12):
    t = acc.copy()
    t["month"] = t["avail"] + k
    parts.append(t)
exp = pd.concat(parts, ignore_index=True)
exp = exp.sort_values(["GVKEY", "month", "avail", "fyear"])
exp = exp.drop_duplicates(["GVKEY", "month"], keep="last")
exp = exp[["GVKEY", "month", "ratio"]]

link = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = link["date"].dt.to_period("M")
link["date"] = (link["month"].dt.to_timestamp() + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["GVKEY"] = link["gvkey"].astype("Int64")
lk = link.dropna(subset=["GVKEY"]).copy()
lk["GVKEY"] = lk["GVKEY"].astype("int64")
lk = lk.merge(exp, on=["GVKEY", "month"], how="left")
link = link.merge(lk[["cusip", "date", "ratio"]].drop_duplicates(["cusip", "date"]),
                  on=["cusip", "date"], how="left")
res = link[["cusip", "date", "ratio"]].rename(columns={"ratio": "value"})
res = res.drop_duplicates(["cusip", "date"])
res["value"] = res["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
