import pandas as pd
import numpy as np
import os


def combine(df):
    df = df.reset_index(drop=True).copy()
    df["_order"] = np.arange(len(df))
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_order"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["revt", "ebitda"]].first()  # first observed (non-null) value per item
    out["datadate"] = g["_dd"].max()
    return out.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "revt", "ebitda"]
    main_a = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
    d1_a = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    rec = pd.concat([combine(main_a), combine(d1_a)], ignore_index=True)

    # availability: six months after the year-end month, valid for 12 months
    rec["avail"] = rec["datadate"].dt.to_period("M") + 6
    rec["val"] = np.where(rec["ebitda"] > 0, (rec["revt"] - rec["ebitda"]) / rec["ebitda"], np.nan)
    rec = rec[["GVKEY", "fyear", "avail", "val"]]
    parts = []
    for k in range(12):
        p = rec.copy()
        p["month"] = p["avail"] + k
        parts.append(p)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "month", "avail", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "month"], keep="last")
    ex = ex[["GVKEY", "month", "val"]]
    ex["GVKEY"] = ex["GVKEY"].astype("int64")

    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["month"] = link["date"].dt.to_period("M")
    link["date"] = (link["month"].dt.to_timestamp("M")).astype("datetime64[ns]")
    link = link.drop_duplicates(["cusip", "month"])
    has = link["gvkey"].notna()
    link["GVKEY"] = link["gvkey"].astype("Int64")
    l1 = link[has].copy()
    l1["GVKEY"] = l1["GVKEY"].astype("int64")
    m = l1.merge(ex, on=["GVKEY", "month"], how="left")
    res = link[["cusip", "date", "month"]].merge(
        m[["cusip", "month", "val"]], on=["cusip", "month"], how="left")
    out = pd.DataFrame({
        "cusip": res["cusip"].astype(str),
        "date": pd.to_datetime(res["date"]).astype("datetime64[ns]"),
        "value": res["val"].astype("float64"),
    })
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
