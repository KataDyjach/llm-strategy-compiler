import pandas as pd
import numpy as np
import os

IN = "/inputs/"


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    pr = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_pr"] = pr
    df = df.sort_values(["GVKEY", "fyear", "_pr", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["revt", "ebitda"]].first()  # first non-null per item in sorted order
    out["dd"] = g["_dd"].max()
    return out.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "revt", "ebitda"]
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d1_a = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    rec = pd.concat([combine(main_a), combine(d1_a)], ignore_index=True)

    rec["avail"] = rec["dd"].dt.year * 12 + rec["dd"].dt.month - 1 + 6
    rec = rec.sort_values(["GVKEY", "avail", "fyear"], kind="mergesort")
    rec = rec.drop_duplicates(["GVKEY", "avail"], keep="last")
    ok = rec["ebitda"] > 0
    rec["val"] = np.where(ok, (rec["revt"] - rec["ebitda"]) / rec["ebitda"].where(ok), np.nan)
    rec = rec[["GVKEY", "avail", "val"]].sort_values("avail")

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["obs"] = d.dt.year * 12 + d.dt.month - 1
    link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")

    sub = link[link["gvkey"].notna()][["gvkey", "obs"]].drop_duplicates()
    sub["GVKEY"] = sub["gvkey"].astype("int64")
    sub = sub.sort_values("obs")
    m = pd.merge_asof(sub[["GVKEY", "obs"]], rec, left_on="obs", right_on="avail",
                      by="GVKEY", direction="backward")
    m["value"] = np.where((m["obs"] - m["avail"]) <= 11, m["val"], np.nan)
    m = m[["GVKEY", "obs", "value"]]

    link["GVKEY"] = link["gvkey"].astype("Int64")
    res = link.merge(m.astype({"GVKEY": "Int64"}), on=["GVKEY", "obs"], how="left")
    res = res[["cusip", "date", "value"]]
    res["value"] = res["value"].astype("float64")
    res = res.drop_duplicates(["cusip", "date"], keep="first")
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
