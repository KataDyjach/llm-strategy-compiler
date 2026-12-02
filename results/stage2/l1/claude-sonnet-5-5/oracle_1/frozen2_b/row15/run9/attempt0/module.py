import numpy as np
import pandas as pd

ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq", "xt"]


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "datadate", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[ITEMS].first()  # first non-null per item in sorted order
    out["datadate"] = g["datadate"].max()
    return out.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear"] + ITEMS
    main_a = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
    d1_a = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    ann = pd.concat([combine(main_a), combine(d1_a)], ignore_index=True)

    pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
    be_inc = ann["seq"].fillna(ann["ceq"] + pref).fillna(ann["at"] - ann["lt"])
    be_exc = (ann["seq"] - pref).fillna(ann["ceq"]).fillna(ann["at"] - ann["lt"] - pref)
    debt = ann["dlc"].fillna(0) + ann["dltt"].fillna(0)
    debt = debt.where(ann["dlc"].notna() | ann["dltt"].notna())
    mib = ann["mib"].fillna(0.0)
    inv = ann["invt"].fillna(0.0)
    num = be_inc + debt + mib - ann["che"] - inv
    val = num / be_exc
    val = val.where(be_exc > 0)
    val = val.replace([np.inf, -np.inf], np.nan)

    dd = pd.to_datetime(ann["datadate"])
    avail = dd.dt.to_period("M") + 6
    rec = pd.DataFrame({
        "gvkey": ann["GVKEY"].astype("int64"),
        "fyear": ann["fyear"],
        "avail": avail.astype("int64"),  # period ordinal (months)
        "value": val.astype("float64"),
    })
    # expand each record to 12 usable months
    parts = []
    for k in range(12):
        p = rec.copy()
        p["m"] = p["avail"] + k
        parts.append(p)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["gvkey", "m", "avail", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["gvkey", "m"], keep="last")
    ex = ex[["gvkey", "m", "value"]]

    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    per = link["date"].dt.to_period("M")
    link["m"] = per.astype("int64")
    link["date"] = (link["date"] + pd.offsets.MonthEnd(0)).dt.normalize().astype("datetime64[ns]")
    link["gvkey"] = link["gvkey"].astype("Int64")
    has = link["gvkey"].notna()
    link["gk"] = link["gvkey"].fillna(-1).astype("int64")
    link = link.merge(ex.rename(columns={"gvkey": "gk"}), on=["gk", "m"], how="left")
    link.loc[~has, "value"] = np.nan
    res = link[["cusip", "date", "value"]].copy()
    res["value"] = res["value"].astype("float64")
    res = res.drop_duplicates(["cusip", "date"], keep="first")
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
