import numpy as np
import pandas as pd

INP = "/inputs/"


def combine(df):
    df = df.reset_index(drop=True).copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    pr = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_pr"] = pr
    df = df.sort_values(["GVKEY", "fyear", "_pr", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["revt", "ebitda"]].first()  # first observed (non-null) value per item
    out["datadate"] = g["_dd"].max()
    return out.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "revt", "ebitda"]
    main_a = pd.read_parquet(INP + "ccm_annual.parquet", columns=cols)
    d1_a = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]

    rec = pd.concat([combine(main_a), combine(d1_a)], ignore_index=True)
    rec["avail"] = rec["datadate"].dt.to_period("M") + 6
    rec["avail_i"] = rec["avail"].astype("int64")  # period ordinal (months)
    ebitda = rec["ebitda"]
    rec["value"] = np.where(ebitda > 0, (rec["revt"] - ebitda) / ebitda, np.nan)
    rec.loc[~np.isfinite(rec["value"]), "value"] = np.nan

    # expand to 12 usable months
    parts = []
    for k in range(12):
        t = rec[["GVKEY", "fyear", "avail_i", "value"]].copy()
        t["m"] = t["avail_i"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "m", "avail_i", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")  # latest availability, later fyear
    ex = ex[["GVKEY", "m", "value"]]

    link = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["m"] = d.dt.to_period("M").astype("int64")
    link["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    link["GVKEY"] = link["gvkey"].astype("Int64")
    link = link.drop_duplicates(["cusip", "date"], keep="first")

    has = link["GVKEY"].notna()
    a = link[has].copy()
    a["GVKEY"] = a["GVKEY"].astype("int64")
    a = a.merge(ex, on=["GVKEY", "m"], how="left")
    res = link[["cusip", "date"]].copy()
    res["value"] = np.nan
    res.loc[has.values, "value"] = a["value"].values
    res["value"] = res["value"].astype("float64")
    res["cusip"] = res["cusip"].astype(str)

    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
