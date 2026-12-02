import numpy as np
import pandas as pd
import os

IN = "/inputs/"
cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "revt", "ebitda"]


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["revt", "ebitda"]].first()  # first observed (non-null) value per item
    out["dd"] = g["_dd"].max()
    return out.reset_index()


main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
acc = pd.concat([combine(main), combine(d1)], ignore_index=True)

acc["avail"] = acc["dd"].dt.year * 12 + acc["dd"].dt.month - 1 + 6
ok = acc["ebitda"] > 0
acc["val"] = np.where(ok & acc["revt"].notna(),
                      (acc["revt"] - acc["ebitda"]) / acc["ebitda"], np.nan)

# expand each fiscal year to its 12 usable months
rep = acc.loc[acc.index.repeat(12), ["GVKEY", "fyear", "avail", "val"]].copy()
rep["m"] = rep["avail"].values + np.tile(np.arange(12), len(acc))
rep = rep.sort_values(["GVKEY", "m", "avail", "fyear"])
rep = rep.drop_duplicates(["GVKEY", "m"], keep="last")  # newest availability, later fyear
rep = rep[["GVKEY", "m", "val"]]

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["m"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["GVKEY"] = link["gvkey"].astype("Int64")

has = link["GVKEY"].notna()
lk = link[has].copy()
lk["GVKEY"] = lk["GVKEY"].astype("int64")
lk = lk.merge(rep, on=["GVKEY", "m"], how="left")
res = link[["cusip", "date"]].copy()
res["value"] = np.nan
res.loc[has.values, "value"] = lk["val"].values
res["value"] = res["value"].astype("float64")
res = res.drop_duplicates(["cusip", "date"], keep="first")

os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
