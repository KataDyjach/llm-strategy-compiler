import numpy as np
import pandas as pd

ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq", "xt"]


def load_family(path):
    cols = ["GVKEY", "datadate", "fyear"] + ITEMS
    df = pd.read_parquet(path, columns=cols)
    df["order"] = np.arange(len(df))
    return df


def combine(df):
    df = df.copy()
    df["datadate"] = pd.to_datetime(df["datadate"])
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "datadate", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[ITEMS].first()  # first observed (non-null) value per item
    comb["datadate"] = g["datadate"].max()
    return comb.reset_index()


def main():
    main_df = load_family("/inputs/ccm_annual.parquet")
    d1_df = load_family("/inputs/ccm_annual_d1.parquet")
    d1_keys = set(d1_df["GVKEY"].unique())
    main_df = main_df[~main_df["GVKEY"].isin(d1_keys)]
    rec = pd.concat([combine(main_df), combine(d1_df)], ignore_index=True)

    pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
    be_inc = rec["seq"].copy()
    be_inc = be_inc.fillna(rec["ceq"] + pref)
    be_inc = be_inc.fillna(rec["at"] - rec["lt"])
    be_exc = (rec["seq"] - pref)
    be_exc = be_exc.fillna(rec["ceq"])
    be_exc = be_exc.fillna(rec["at"] - rec["lt"] - pref)
    debt = rec["dlc"].fillna(0.0) + rec["dltt"].fillna(0.0)
    debt = debt.where(rec["dlc"].notna() | rec["dltt"].notna())
    mib = rec["mib"].fillna(0.0)
    inv = rec["invt"].fillna(0.0)
    num = be_inc + debt + mib - rec["che"] - inv
    val = num / be_exc
    val = val.where(be_exc > 0)
    val = val.replace([np.inf, -np.inf], np.nan)

    rec["val"] = val.astype("float64")
    rec["avail"] = (rec["datadate"].dt.year.astype("int64") * 12
                    + rec["datadate"].dt.month.astype("int64") - 1 + 6).astype("int64")
    rec = rec[["GVKEY", "fyear", "avail", "val"]]
    rec = rec.sort_values(["GVKEY", "avail", "fyear"])
    rec = rec.drop_duplicates(["GVKEY", "avail"], keep="last")
    rec = rec.sort_values("avail").reset_index(drop=True)
    rec["GVKEY"] = rec["GVKEY"].astype("int64")
    rec["avail"] = rec["avail"].astype("int64")
    rec = rec.rename(columns={"GVKEY": "gvkey"})

    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["mnum"] = (d.dt.year.astype("int64") * 12 + d.dt.month.astype("int64") - 1).astype("int64")
    link["date"] = d.dt.to_period("M").dt.to_timestamp("M").astype("datetime64[ns]")
    link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

    out_val = np.full(len(link), np.nan)
    has = link["gvkey"].notna().to_numpy()
    obs = link.loc[has, ["gvkey", "mnum"]].copy()
    obs["gvkey"] = obs["gvkey"].astype("int64")
    obs["mnum"] = obs["mnum"].astype("int64")
    uobs = obs.drop_duplicates().sort_values("mnum").reset_index(drop=True)
    m = pd.merge_asof(uobs, rec,
                      left_on="mnum", right_on="avail", by="gvkey",
                      direction="backward")
    m.loc[m["mnum"] > m["avail"] + 11, "val"] = np.nan
    m = m[["gvkey", "mnum", "val"]]
    obs = obs.reset_index().merge(m, on=["gvkey", "mnum"], how="left").set_index("index")
    out_val[np.where(has)[0]] = obs["val"].to_numpy()

    res = pd.DataFrame({"cusip": link["cusip"].astype(str),
                        "date": link["date"],
                        "value": out_val.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
