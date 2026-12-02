import pandas as pd
import numpy as np

IN = "/inputs/"
cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "revt", "ebitda"]


def combine(df):
    df = df[cols].copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["revt", "ebitda"]].first()  # first observed (non-null) value
    out["dd"] = g["_dd"].max()
    return out.reset_index()


main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
rec = pd.concat([combine(main), combine(d1)], ignore_index=True)

rec["avail"] = rec["dd"].dt.to_period("M").astype("int64") + 6  # period ordinal of first usable month
rec["val"] = np.where(rec["ebitda"] > 0, (rec["revt"] - rec["ebitda"]) / rec["ebitda"], np.nan)
rec = rec[["GVKEY", "fyear", "avail", "val"]]

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["gvkey"] = link["gvkey"].astype("Int64")
link["mper"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["mord"] = link["mper"].astype("int64")

gv = set(link["gvkey"].dropna().astype("int64").unique())
rec = rec[rec["GVKEY"].isin(gv)]

# expand each record to 12 usable months
parts = []
for k in range(12):
    t = rec.copy()
    t["mord"] = t["avail"] + k
    parts.append(t)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "mord", "avail", "fyear"], kind="mergesort")
ex = ex.drop_duplicates(["GVKEY", "mord"], keep="last")[["GVKEY", "mord", "val"]]
ex = ex.rename(columns={"GVKEY": "gvkey_i"})

link["gvkey_i"] = link["gvkey"].astype("float64")
ex["gvkey_i"] = ex["gvkey_i"].astype("float64")
m = link.merge(ex, on=["gvkey_i", "mord"], how="left")
m["date"] = m["mper"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
res = m[["cusip", "date", "val"]].rename(columns={"val": "value"})
res["value"] = res["value"].astype("float64")
res = res.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
