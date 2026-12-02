import numpy as np
import pandas as pd

IN = "/inputs/"
cols = ["GVKEY", "fyear", "datadate", "cogs", "xt", "revt", "ebitda"]

main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)

# family selection: D1 history for GVKEYs present in D1, main for others
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"])
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["revt", "ebitda"]].first()  # first observed value per item
    out["dd"] = g["_dd"].max()
    return out.reset_index()


parts = [combine(x) for x in (main, d1) if len(x)]
acc = pd.concat(parts, ignore_index=True)
acc["ym"] = acc["dd"].dt.year * 12 + acc["dd"].dt.month - 1
acc["avail"] = acc["ym"] + 6
ok = acc["ebitda"] > 0
acc["ol"] = np.where(ok, (acc["revt"] - acc["ebitda"]) / acc["ebitda"].where(ok), np.nan)
acc = acc[["GVKEY", "fyear", "avail", "ol"]]
acc = acc.sort_values(["avail", "fyear"]).reset_index(drop=True)

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"])
link["m"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
link["date"] = link["date"] + pd.offsets.MonthEnd(0)
link = link.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

has = link["gvkey"].notna()
q = pd.DataFrame({"gvkey": link.loc[has, "gvkey"].astype("int64").values,
                  "m": link.loc[has, "m"].astype("int64").values,
                  "idx": link.index[has].values})
q = q.sort_values("m")
acc2 = acc.rename(columns={"GVKEY": "gvkey"}).sort_values("avail")
mg = pd.merge_asof(q, acc2, left_on="m", right_on="avail", by="gvkey",
                   direction="backward", allow_exact_matches=True)
valid = (mg["m"] - mg["avail"]) <= 11
vals = np.where(valid, mg["ol"], np.nan)

link["value"] = np.nan
link.loc[mg["idx"].values, "value"] = vals
res = link[["cusip", "date", "value"]].copy()
res["value"] = res["value"].astype("float64")
res.loc[~np.isfinite(res["value"]), "value"] = np.nan

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
