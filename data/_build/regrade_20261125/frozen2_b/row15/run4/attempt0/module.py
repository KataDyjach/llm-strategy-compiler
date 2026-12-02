import numpy as np
import pandas as pd

INP = "/inputs/"
ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq", "xt"]


def combine(df):
    df = df[["GVKEY", "datadate", "fyear"] + ITEMS].copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[ITEMS].first()  # first non-null per item in sorted order
    out["_dd"] = g["_dd"].max()
    return out.reset_index()


def main():
    main_df = pd.read_parquet(INP + "ccm_annual.parquet",
                              columns=["GVKEY", "datadate", "fyear"] + ITEMS)
    d1_df = pd.read_parquet(INP + "ccm_annual_d1.parquet",
                            columns=["GVKEY", "datadate", "fyear"] + ITEMS)
    d1_keys = set(d1_df["GVKEY"].unique())
    main_df = main_df[~main_df["GVKEY"].isin(d1_keys)]
    rec = pd.concat([combine(main_df), combine(d1_df)], ignore_index=True)

    # leverage per record
    pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
    be_incl = rec["seq"].copy()
    be_incl = be_incl.fillna(rec["ceq"] + pref).fillna(rec["at"] - rec["lt"])
    be_excl = (rec["seq"] - pref)
    be_excl = be_excl.fillna(rec["ceq"]).fillna(rec["at"] - rec["lt"] - pref)
    debt = rec["dlc"].fillna(0) + rec["dltt"].fillna(0)
    debt = debt.where(rec["dlc"].notna() | rec["dltt"].notna())
    mib = rec["mib"].fillna(0.0)
    inv = rec["invt"].fillna(0.0)
    num = be_incl + debt + mib - rec["che"] - inv
    lev = num / be_excl
    lev = lev.where(be_excl > 0)
    lev = lev.replace([np.inf, -np.inf], np.nan)

    dd = rec["_dd"]
    avail = dd.dt.year * 12 + dd.dt.month - 1 + 6
    r = pd.DataFrame({"gvkey": rec["GVKEY"].astype("int64"),
                      "fyear": rec["fyear"].astype("int64"),
                      "avail": avail.astype("int64"),
                      "lev": lev.values})
    parts = []
    for k in range(12):
        t = r.copy()
        t["m"] = t["avail"] + k
        parts.append(t)
    exp = pd.concat(parts, ignore_index=True)
    exp = exp.sort_values(["gvkey", "m", "avail", "fyear"])
    exp = exp.drop_duplicates(["gvkey", "m"], keep="last")
    exp = exp[["gvkey", "m", "lev"]]

    link = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    link["m"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
    link["gvkey"] = link["gvkey"].astype("Int64")
    link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

    has = link["gvkey"].notna()
    left = link[["cusip", "date", "m"]].copy()
    left["gvkey"] = link["gvkey"].fillna(-1).astype("int64")
    res = left.merge(exp, on=["gvkey", "m"], how="left")
    res.loc[~has.values, "lev"] = np.nan
    out = pd.DataFrame({"cusip": res["cusip"].astype(str),
                        "date": res["date"],
                        "value": res["lev"].astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
