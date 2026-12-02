import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq", "xt"]


def combine(df):
    df = df.copy()
    df["order"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"])
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "dd", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[ITEMS].first()  # first non-null per item in sorted order
    out["dd"] = g["dd"].max()
    return out.reset_index()


def main():
    cols = ["GVKEY", "fyear", "datadate"] + ITEMS
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d1_a = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    acc = pd.concat([combine(main_a), combine(d1_a)], ignore_index=True)

    # book leverage per fiscal-year record
    pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
    be_incl = acc["seq"].fillna(acc["ceq"] + pref).fillna(acc["at"] - acc["lt"])
    be_excl = (acc["seq"] - pref).fillna(acc["ceq"]).fillna(acc["at"] - acc["lt"] - pref)
    debt = acc["dlc"].add(acc["dltt"], fill_value=np.nan)
    debt = np.where(acc["dlc"].notna() & acc["dltt"].notna(), acc["dlc"] + acc["dltt"],
                    np.where(acc["dlc"].notna(), acc["dlc"],
                             np.where(acc["dltt"].notna(), acc["dltt"], np.nan)))
    mib = acc["mib"].fillna(0.0)
    inv = acc["invt"].fillna(0.0)
    num = be_incl + debt + mib - acc["che"] - inv
    val = num / be_excl
    val = val.where(be_excl > 0)
    val = val.replace([np.inf, -np.inf], np.nan)
    acc["val"] = val
    acc["avail"] = acc["dd"].dt.year * 12 + acc["dd"].dt.month - 1 + 6

    rec = acc[["GVKEY", "fyear", "avail", "val"]].copy()
    # expand to 12 usable months
    parts = []
    for k in range(12):
        r = rec.copy()
        r["m"] = r["avail"] + k
        parts.append(r)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "m", "avail", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")
    ex = ex[["GVKEY", "m", "val"]]

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["m"] = d.dt.year * 12 + d.dt.month - 1
    link["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    link["GVKEY"] = link["gvkey"].astype("Int64")
    link = link.drop_duplicates(["cusip", "date"], keep="first")
    has = link["GVKEY"].notna()
    l1 = link[has].copy()
    l1["GVKEY"] = l1["GVKEY"].astype("int64")
    l1 = l1.merge(ex, on=["GVKEY", "m"], how="left")
    res = link[["cusip", "date", "m"]].merge(
        l1[["cusip", "date", "val"]], on=["cusip", "date"], how="left")
    res = res.rename(columns={"val": "value"})[["cusip", "date", "value"]]
    res["value"] = res["value"].astype("float64")
    res = res.drop_duplicates(["cusip", "date"])
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
