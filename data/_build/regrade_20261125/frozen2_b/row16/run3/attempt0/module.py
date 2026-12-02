import pandas as pd
import numpy as np
import os

IN = "/inputs/"
ITEMS = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]


def mord(s):
    s = pd.to_datetime(s)
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def combine(df, has_cur):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["datadate"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["_pri", "datadate", "_ord"], kind="mergesort")
    cols = ITEMS + (["curncd"] if has_cur else [])
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["datadate"] = g["datadate"].max()
    out = out.reset_index()
    if not has_cur:
        out["curncd"] = "USD"
    else:
        out["curncd"] = out["curncd"].fillna("CAD")
    return out


def main():
    cols_m = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    am = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols_m)
    ad = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols_m + ["curncd"])
    d1keys = set(ad["GVKEY"].unique())
    am = am[~am["GVKEY"].isin(d1keys)]
    acc = pd.concat([combine(am, False), combine(ad, True)], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx.dropna(subset=["exratm"])
    fx["m"] = mord(fx["datadate"])
    fxf = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack("tocurm")
    acc["fm"] = mord(acc["datadate"])
    fxr = fxf.reindex(acc["fm"].values)
    usd = fxr["USD"].values if "USD" in fxr.columns else np.full(len(acc), np.nan)
    cur = acc["curncd"].values
    other = np.full(len(acc), np.nan)
    for c in np.unique(cur):
        if c == "USD":
            continue
        if c in fxr.columns:
            msk = cur == c
            other[msk] = fxr[c].values[msk]
    fxrate = np.where(cur == "USD", 1.0, usd / other)
    acc["fx"] = fxrate

    # accounting numerator (local currency)
    pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
    debt = acc["dlc"].add(acc["dltt"], fill_value=np.nan)
    debt = np.where(acc["dlc"].notna() & acc["dltt"].notna(), acc["dlc"] + acc["dltt"],
                    np.where(acc["dlc"].notna(), acc["dlc"], acc["dltt"]))
    net = debt + acc["mib"].fillna(0.0) + pref - acc["che"] - acc["invt"].fillna(0.0)
    acc["net_usd"] = net * acc["fx"]
    acc["avail"] = acc["fm"] + 6
    acc = acc[["GVKEY", "fyear", "avail", "net_usd"]]
    acc = acc.sort_values(["avail", "fyear"]).drop_duplicates(["GVKEY", "avail"], keep="last")
    acc = acc.rename(columns={"GVKEY": "gvkey"})
    acc["gvkey"] = acc["gvkey"].astype("int64")
    acc = acc.sort_values("avail")

    # panel
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = mord(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"], keep="first")
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = mord(lk["date"])
    lk = lk.drop_duplicates(["cusip", "m"], keep="first")
    p = eq.merge(lk[["cusip", "m", "gvkey"]], on=["cusip", "m"], how="left")
    p = p.reset_index(drop=True)
    p["row"] = np.arange(len(p))

    has = p["gvkey"].notna()
    q = p.loc[has, ["row", "m", "gvkey"]].copy()
    q["gvkey"] = q["gvkey"].astype("int64")
    q = q.sort_values("m")
    mg = pd.merge_asof(q, acc.rename(columns={"avail": "m"}).assign(av=lambda d: d["m"]),
                       on="m", by="gvkey", direction="backward")
    ok = (mg["m"] - mg["av"]) <= 11
    mg["net_usd"] = np.where(ok, mg["net_usd"], np.nan)
    p["net_usd"] = np.nan
    p.loc[mg["row"].values, "net_usd"] = mg["net_usd"].values

    E = p["mcap"] / 1000.0
    E = E.where(E > 0)
    val = (E + p["net_usd"]) / E
    val = val.replace([np.inf, -np.inf], np.nan)
    out = pd.DataFrame({"cusip": p["cusip"].astype(str),
                        "date": pd.to_datetime(p["date"]).astype("datetime64[ns]"),
                        "value": val.astype("float64")})
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
