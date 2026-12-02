import numpy as np
import pandas as pd

INP = "/inputs/"
ITEMS = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv", "cogs", "xt"]


def build_annual():
    cols = ["GVKEY", "datadate", "fyear"] + ITEMS
    main = pd.read_parquet(INP + "ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    d1_keys = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1_keys)].copy()
    main["cur"] = "USD"
    main["ord"] = np.arange(len(main))
    d1["cur"] = d1["curncd"].fillna("CAD").astype(str).str.strip().str.upper()
    d1 = d1.drop(columns=["curncd"])
    d1["ord"] = np.arange(len(d1))
    main["fam"] = 0
    d1["fam"] = 1
    df = pd.concat([main, d1], ignore_index=True)
    df["dd"] = pd.to_datetime(df["datadate"])
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "dd", "fam", "ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[ITEMS + ["cur"]].first()
    comb["dd"] = g["dd"].max()
    comb = comb.reset_index()
    comb["dmi"] = comb["dd"].dt.year * 12 + comb["dd"].dt.month - 1
    comb["avail"] = comb["dmi"] + 6
    return comb


def build_fx():
    fx = pd.read_parquet(INP + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    d = pd.to_datetime(fx["datadate"])
    fx["mi"] = d.dt.year * 12 + d.dt.month - 1
    fx["tocurm"] = fx["tocurm"].astype(str).str.strip().str.upper()
    first = fx.groupby(["mi", "tocurm"], sort=False)["exratm"].first()
    return first.to_dict()


def main():
    comb = build_annual()
    fxd = build_fx()

    # FX per record
    fxv = np.full(len(comb), np.nan)
    for i, (mi, cur) in enumerate(zip(comb["dmi"].values, comb["cur"].values)):
        if cur == "USD":
            fxv[i] = 1.0
        else:
            u = fxd.get((mi, "USD"))
            c = fxd.get((mi, cur))
            if u is not None and c is not None and c != 0:
                fxv[i] = u / c
    comb["fx"] = fxv

    pref = comb["pstkrv"].copy()
    pref = pref.fillna(comb["pstkl"]).fillna(comb["pstk"]).fillna(0.0)
    both = comb["dlc"].notna() | comb["dltt"].notna()
    debt = comb["dlc"].fillna(0) + comb["dltt"].fillna(0)
    debt = debt.where(both)
    net = debt + comb["mib"].fillna(0) + pref - comb["che"] - comb["invt"].fillna(0)
    comb["net_usd"] = net * comb["fx"]
    rec = comb[["GVKEY", "fyear", "avail", "net_usd"]].copy()
    rec = rec.sort_values(["avail", "fyear"], kind="mergesort")
    rec = rec.drop_duplicates(["GVKEY", "avail"], keep="last")
    rec = rec.rename(columns={"GVKEY": "gvkey"})
    rec["gvkey"] = rec["gvkey"].astype("int64")
    rec["avail"] = rec["avail"].astype("int64")

    link = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
    eq = pd.read_parquet(INP + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    link["mi"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype("int64")
    eq["mi"] = (eq["date"].dt.year * 12 + eq["date"].dt.month - 1).astype("int64")
    link = link.drop(columns=["date"]).drop_duplicates(["cusip", "mi"], keep="first")
    eq = eq.drop_duplicates(["cusip", "mi"], keep="first")
    df = eq.merge(link, on=["cusip", "mi"], how="left")
    df["date"] = (df["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")

    df["net_usd"] = np.nan
    has = df["gvkey"].notna()
    left = df.loc[has, ["gvkey", "mi"]].copy()
    left["gvkey"] = left["gvkey"].astype("int64")
    left["idx"] = left.index
    left = left.sort_values("mi", kind="mergesort")
    m = pd.merge_asof(left, rec.sort_values("avail", kind="mergesort"),
                      left_on="mi", right_on="avail", by="gvkey", direction="backward")
    ok = (m["mi"] - m["avail"] <= 11) & m["avail"].notna()
    vals = m["net_usd"].where(ok)
    df.loc[m["idx"].values, "net_usd"] = vals.values

    E = df["mcap"] / 1000.0
    E = E.where(E > 0)
    value = (E + df["net_usd"]) / E
    value = value.replace([np.inf, -np.inf], np.nan)
    out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"],
                        "value": value.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
