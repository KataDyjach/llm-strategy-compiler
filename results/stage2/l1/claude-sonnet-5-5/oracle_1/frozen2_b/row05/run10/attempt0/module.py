import pandas as pd
import numpy as np
import os

IN = "/inputs/"
ITEMS = ["cogs", "xt", "dlc", "dltt", "ebitda"]


def build_family(path, order_offset):
    df = pd.read_parquet(path, columns=["GVKEY", "fyear", "datadate"] + ITEMS)
    df["order"] = np.arange(len(df)) + order_offset
    df["datadate"] = pd.to_datetime(df["datadate"])
    return df


def combine(df):
    df = df.copy()
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "datadate", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[["dlc", "dltt", "ebitda"]].first()
    comb["datadate"] = g["datadate"].max()
    return comb.reset_index()


main = build_family(IN + "ccm_annual.parquet", 0)
d1 = build_family(IN + "ccm_annual_d1.parquet", 0)
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
rec = pd.concat([combine(main), combine(d1)], ignore_index=True)

# availability
dd = rec["datadate"]
rec["avail"] = dd.dt.year * 12 + (dd.dt.month - 1) + 6
debt = rec["dlc"].fillna(0) + rec["dltt"].fillna(0)
debt[rec["dlc"].isna() & rec["dltt"].isna()] = np.nan
rec["ratio"] = np.where(rec["ebitda"] > 0, debt / rec["ebitda"], np.nan)
rec["avail_date"] = dd
rec = rec[["GVKEY", "fyear", "avail", "avail_date", "ratio"]]

# expand to 12 months
parts = []
for k in range(12):
    t = rec.copy()
    t["m"] = t["avail"] + k
    parts.append(t)
exp = pd.concat(parts, ignore_index=True)
exp = exp.sort_values(["GVKEY", "m", "avail_date", "fyear"], kind="mergesort")
exp = exp.drop_duplicates(["GVKEY", "m"], keep="last")
exp = exp[["GVKEY", "m", "ratio"]]

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["m"] = d.dt.year * 12 + (d.dt.month - 1)
link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["GVKEY"] = link["gvkey"].astype("Int64")
link = link.drop(columns="gvkey")

exp["GVKEY"] = exp["GVKEY"].astype("Int64")
out = link.merge(exp, on=["GVKEY", "m"], how="left")
out = out.drop_duplicates(["cusip", "date"], keep="first")
res = pd.DataFrame({
    "cusip": out["cusip"].astype(str),
    "date": out["date"].astype("datetime64[ns]"),
    "value": out["ratio"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
