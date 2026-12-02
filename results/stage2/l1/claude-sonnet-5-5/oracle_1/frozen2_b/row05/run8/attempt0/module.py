import pandas as pd, numpy as np

INP = "/inputs/"
items = ["dlc", "dltt", "ebitda", "cogs", "xt"]


def combine(df):
    df = df.copy()
    df["ord"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"])
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "dd", "ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["dlc", "dltt", "ebitda"]].first()
    out["dd"] = g["dd"].max()
    return out.reset_index()


cols = ["GVKEY", "datadate", "fyear", "dlc", "dltt", "ebitda", "cogs", "xt"]
main = pd.read_parquet(INP + "ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=cols)
d1keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1keys)]
rec = pd.concat([combine(main), combine(d1)], ignore_index=True)

rec["P"] = rec["dd"].dt.to_period("M")
debt = rec[["dlc", "dltt"]].sum(axis=1, min_count=1)
rec["val"] = np.where(rec["ebitda"] > 0, debt / rec["ebitda"].where(rec["ebitda"] > 0), np.nan)
rec["avail"] = rec["P"].apply(lambda p: p.ordinal) + 6  # ordinal of first usable month

# expand to 12 usable months
parts = []
for k in range(12):
    t = rec[["GVKEY", "fyear", "avail", "val"]].copy()
    t["m"] = t["avail"] + k
    parts.append(t)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "m", "avail", "fyear"])
ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")
ex = ex[["GVKEY", "m", "val"]]

link = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["m"] = link["date"].dt.year * 12 + (link["date"].dt.month - 1)
link["date"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["GVKEY"] = link["gvkey"].astype("Int64")
link = link.drop_duplicates(["cusip", "date"])

ex["GVKEY"] = ex["GVKEY"].astype("Int64")
res = link.merge(ex, on=["GVKEY", "m"], how="left")
res["value"] = res["val"].astype("float64")
res = res[["cusip", "date", "value"]]

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
