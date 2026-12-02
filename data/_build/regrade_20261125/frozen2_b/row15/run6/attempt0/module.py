import numpy as np
import pandas as pd

ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq", "xt"]


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[ITEMS].first()  # first non-null per item in sorted order
    out["_dd"] = g["_dd"].max()
    return out.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear"] + ITEMS
    main_a = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d1["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    rec = pd.concat([combine(main_a), combine(d1)], ignore_index=True)

    # characteristic computation per fiscal-year record
    pref = rec["pstkrv"].combine_first(rec["pstkl"]).combine_first(rec["pstk"]).fillna(0.0)
    seq = rec["seq"]
    be_incl = seq.combine_first(rec["ceq"] + pref).combine_first(rec["at"] - rec["lt"])
    be_excl = (seq - pref).combine_first(rec["ceq"]).combine_first(rec["at"] - rec["lt"] - pref)
    debt = rec["dlc"].fillna(0.0) + rec["dltt"].fillna(0.0)
    debt = debt.where(rec["dlc"].notna() | rec["dltt"].notna())
    mib = rec["mib"].fillna(0.0)
    inv = rec["invt"].fillna(0.0)
    num = be_incl + debt + mib - rec["che"] - inv
    lev = num / be_excl
    lev = lev.where(be_excl > 0)
    lev = lev.replace([np.inf, -np.inf], np.nan)

    dm = rec["_dd"].dt.year * 12 + rec["_dd"].dt.month
    base = pd.DataFrame({"gvkey": rec["GVKEY"].astype("int64"), "fyear": rec["fyear"],
                         "avail": dm, "lev": lev}).dropna(subset=["avail"])
    base["avail"] = base["avail"].astype("int64") + 6
    parts = []
    for k in range(12):
        p = base.copy()
        p["om"] = p["avail"] + k
        parts.append(p)
    exp = pd.concat(parts, ignore_index=True)
    exp = exp.sort_values(["gvkey", "om", "avail", "fyear"])
    exp = exp.drop_duplicates(["gvkey", "om"], keep="last")[["gvkey", "om", "lev"]]

    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["om"] = d.dt.year * 12 + d.dt.month
    link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    link = link.drop_duplicates(["cusip", "date"], keep="first")
    link["gvkey"] = link["gvkey"].astype("Int64")
    has = link["gvkey"].notna()
    link["gvkey_i"] = link["gvkey"].fillna(-1).astype("int64")
    m = link.merge(exp.rename(columns={"gvkey": "gvkey_i"}), on=["gvkey_i", "om"], how="left")
    m.loc[~m["gvkey"].notna().values, "lev"] = np.nan
    res = pd.DataFrame({"cusip": m["cusip"].astype(str), "date": m["date"],
                        "value": m["lev"].astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
