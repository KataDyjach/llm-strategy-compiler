import numpy as np
import pandas as pd

ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq", "xt"]


def load(path):
    df = pd.read_parquet(path, columns=["GVKEY", "datadate", "fyear"] + ITEMS)
    df["order"] = np.arange(len(df))
    return df


def combine(df):
    df = df.copy()
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["dd"] = pd.to_datetime(df["datadate"])
    df = df.sort_values(["GVKEY", "fyear", "prio", "dd", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[ITEMS].first()  # first non-null per item in sorted order
    comb["dd"] = g["dd"].max()
    return comb.reset_index()


def main():
    main_df = load("/inputs/ccm_annual.parquet")
    d1 = load("/inputs/ccm_annual_d1.parquet")
    d1_keys = set(d1["GVKEY"].unique())
    main_df = main_df[~main_df["GVKEY"].isin(d1_keys)]
    acc = pd.concat([combine(main_df), combine(d1)], ignore_index=True)

    # availability month index: year end month + 6
    acc["avail"] = acc["dd"].dt.year * 12 + acc["dd"].dt.month - 1 + 6

    pref = acc["pstkrv"].combine_first(acc["pstkl"]).combine_first(acc["pstk"]).fillna(0.0)
    be_incl = acc["seq"].combine_first(acc["ceq"] + pref).combine_first(acc["at"] - acc["lt"])
    be_excl = (acc["seq"] - pref).combine_first(acc["ceq"]).combine_first(acc["at"] - acc["lt"] - pref)
    debt = acc["dlc"].fillna(0) + acc["dltt"].fillna(0)
    debt = debt.where(acc["dlc"].notna() | acc["dltt"].notna())
    mib = acc["mib"].fillna(0.0)
    inv = acc["invt"].fillna(0.0)
    val = (be_incl + debt + mib - acc["che"] - inv) / be_excl
    val = val.where(be_excl > 0)
    acc["val"] = val.astype("float64")
    acc = acc[["GVKEY", "fyear", "avail", "val"]]

    # expand each record over its 12 usable months
    parts = []
    for k in range(12):
        t = acc.copy()
        t["m"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "m", "avail", "fyear"])
    ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")[["GVKEY", "m", "val"]]

    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["m"] = d.dt.year * 12 + d.dt.month - 1
    link["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    link["GVKEY"] = link["gvkey"].astype("Int64")
    link = link.drop_duplicates(["cusip", "date"], keep="first")

    has = link["GVKEY"].notna()
    left = link.loc[has, ["cusip", "date", "m", "GVKEY"]].copy()
    left["GVKEY"] = left["GVKEY"].astype("int64")
    ex["GVKEY"] = ex["GVKEY"].astype("int64")
    ex["m"] = ex["m"].astype("int64")
    left["m"] = left["m"].astype("int64")
    mg = left.merge(ex, on=["GVKEY", "m"], how="left")

    out = link[["cusip", "date"]].merge(mg[["cusip", "date", "val"]],
                                        on=["cusip", "date"], how="left")
    out = out.rename(columns={"val": "value"})
    out["value"] = out["value"].astype("float64")
    out["value"] = out["value"].replace([np.inf, -np.inf], np.nan)
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
