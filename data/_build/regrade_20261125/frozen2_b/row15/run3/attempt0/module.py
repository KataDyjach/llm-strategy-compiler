import numpy as np
import pandas as pd

ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq", "xt"]


def combine(df):
    df = df.copy()
    df["order"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"])
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "dd", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[ITEMS].first()  # first non-null per item in sorted order
    comb["dd"] = g["dd"].max()
    return comb.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear"] + ITEMS
    main_df = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d1["GVKEY"].unique())
    main_df = main_df[~main_df["GVKEY"].isin(d1_keys)]
    rec = pd.concat([combine(main_df), combine(d1)], ignore_index=True)

    # leverage
    pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
    be_incl = rec["seq"].fillna(rec["ceq"] + pref).fillna(rec["at"] - rec["lt"])
    be_excl = (rec["seq"] - pref).fillna(rec["ceq"]).fillna(rec["at"] - rec["lt"] - pref)
    debt = rec["dlc"].fillna(0.0) + rec["dltt"].fillna(0.0)
    debt = debt.where(rec["dlc"].notna() | rec["dltt"].notna())
    mib = rec["mib"].fillna(0.0)
    inv = rec["invt"].fillna(0.0)
    num = be_incl + debt + mib - rec["che"] - inv
    lev = num / be_excl
    lev = lev.where(be_excl > 0)
    lev = lev.replace([np.inf, -np.inf], np.nan)

    rec["lev"] = lev
    rec["avail"] = rec["dd"].dt.year * 12 + rec["dd"].dt.month - 1 + 6
    rec = rec[["GVKEY", "fyear", "avail", "lev"]]
    rec = rec.sort_values(["GVKEY", "avail", "fyear"])
    rec = rec.drop_duplicates(["GVKEY", "avail"], keep="last")  # later fiscal year wins
    rec = rec.sort_values("avail").reset_index(drop=True)

    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["mi"] = d.dt.year * 12 + d.dt.month - 1
    link["date_out"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    link["gvkey"] = link["gvkey"].astype("Int64")
    link = link.reset_index(drop=True)
    link["rid"] = np.arange(len(link))

    ok = link[link["gvkey"].notna()].copy()
    ok["gvkey"] = ok["gvkey"].astype("int64")
    ok = ok.sort_values("mi")
    m = pd.merge_asof(ok, rec.rename(columns={"GVKEY": "gvkey"}),
                      left_on="mi", right_on="avail", by="gvkey",
                      direction="backward")
    m["value"] = np.where((m["mi"] - m["avail"]) <= 11, m["lev"], np.nan)
    link["value"] = np.nan
    link.loc[m["rid"].values, "value"] = m["value"].values

    out = link[["cusip", "date_out", "value"]].rename(columns={"date_out": "date"})
    out["value"] = out["value"].astype("float64")
    out = out.drop_duplicates(["cusip", "date"], keep="first")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
