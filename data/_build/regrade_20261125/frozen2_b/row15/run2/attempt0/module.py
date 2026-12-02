import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq", "xt"]


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"])
    prio = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_prio"] = prio
    df = df.sort_values(["GVKEY", "fyear", "_prio", "dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[ITEMS].first()          # first non-null per item in sorted order
    out["dd"] = g["dd"].max()
    return out.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear"] + ITEMS
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d1_a = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    ann = pd.concat([combine(main_a), combine(d1_a)], ignore_index=True)

    pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
    be_inc = ann["seq"].copy()
    be_inc = be_inc.fillna(ann["ceq"] + pref)
    be_inc = be_inc.fillna(ann["at"] - ann["lt"])
    be_ex = (ann["seq"] - pref)
    be_ex = be_ex.fillna(ann["ceq"])
    be_ex = be_ex.fillna(ann["at"] - ann["lt"] - pref)
    debt = ann["dlc"].fillna(0) + ann["dltt"].fillna(0)
    debt = debt.where(ann["dlc"].notna() | ann["dltt"].notna())
    num = be_inc + debt + ann["mib"].fillna(0) - ann["che"] - ann["invt"].fillna(0)
    lev = num / be_ex
    lev = lev.where(be_ex > 0)
    lev = lev.replace([np.inf, -np.inf], np.nan)

    rec = pd.DataFrame({
        "gvkey": ann["GVKEY"].astype("int64"),
        "fyear": ann["fyear"].astype("int64"),
        "avail": (ann["dd"].dt.year * 12 + ann["dd"].dt.month - 1 + 6).astype("int64"),
        "lev": lev.values,
    })
    rec = rec.sort_values(["gvkey", "avail", "fyear"])
    rec = rec.drop_duplicates(["gvkey", "avail"], keep="last")
    rec = rec.sort_values(["avail", "gvkey"]).reset_index(drop=True)

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["mi"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
    link["outdate"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    link = link.drop_duplicates(["cusip", "outdate"], keep="first").reset_index(drop=True)

    valid = link["gvkey"].notna()
    pairs = link.loc[valid, ["gvkey", "mi"]].copy()
    pairs["gvkey"] = pairs["gvkey"].astype("int64")
    pairs = pairs.drop_duplicates().sort_values("mi").reset_index(drop=True)

    m = pd.merge_asof(pairs, rec.rename(columns={"avail": "mi"}).assign(avail=rec["avail"].values),
                      on="mi", by="gvkey", direction="backward")
    m["val"] = np.where((m["mi"] - m["avail"]) <= 11, m["lev"], np.nan)
    m = m[["gvkey", "mi", "val"]]

    link["gvkey2"] = link["gvkey"].astype("Int64")
    left = link[["cusip", "outdate", "mi", "gvkey2"]].copy()
    left["gvkey"] = left["gvkey2"].astype("float64")
    m["gvkey"] = m["gvkey"].astype("float64")
    res = left.merge(m, on=["gvkey", "mi"], how="left")
    res.loc[res["gvkey"].isna(), "val"] = np.nan

    out = pd.DataFrame({
        "cusip": res["cusip"].astype(str),
        "date": res["outdate"].astype("datetime64[ns]"),
        "value": res["val"].astype("float64"),
    })
    out = out.drop_duplicates(["cusip", "date"])
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
