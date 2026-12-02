import pandas as pd, numpy as np

IN = "/inputs/"
ITEMS = ["at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq"]


def midx(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


def combine(df, extra=()):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    cols = ITEMS + list(extra)
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["_dd"] = g["_dd"].max()
    return out.reset_index()


def main():
    # annual families
    cols_m = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    am = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols_m)
    ad = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols_m + ["curncd"])
    d1keys = set(ad["GVKEY"].unique())
    am = am[~am["GVKEY"].isin(d1keys)]
    cm = combine(am)
    cm["curncd"] = "USD"
    cd = combine(ad, extra=["curncd"])
    cd["curncd"] = cd["curncd"].fillna("CAD")
    ann = pd.concat([cm, cd], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["m"] = midx(fx["datadate"])
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack()
    ann["m_dd"] = (ann["_dd"].dt.year * 12 + ann["_dd"].dt.month - 1).astype("int64")
    usd = fx["USD"] if "USD" in fx.columns else pd.Series(dtype=float)
    fxrate = np.full(len(ann), np.nan)
    cur = ann["curncd"].values
    for c in pd.unique(cur):
        mask = cur == c
        if c == "USD":
            fxrate[mask] = 1.0
        elif c in fx.columns:
            r = (usd / fx[c])
            fxrate[mask] = ann.loc[mask, "m_dd"].map(r).values
    ann["fx"] = fxrate

    pref = ann["pstkrv"].combine_first(ann["pstkl"]).combine_first(ann["pstk"]).fillna(0.0)
    be = ann["seq"].combine_first(ann["ceq"] + pref).combine_first(ann["at"] - ann["lt"])
    be = be.where(be > 0)
    ann["be_usd"] = be * ann["fx"]
    ann["avail"] = ann["m_dd"] + 6
    ann = ann[["GVKEY", "fyear", "avail", "be_usd"]].sort_values(["avail", "fyear"], kind="mergesort")

    # panel
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    eq["cusip_o"] = eq["cusip"].astype(str)
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")
    eq["m"] = (eq["date"].dt.year * 12 + eq["date"].dt.month - 1).astype("int64")
    lk = lk.drop_duplicates(["cusip", "m"])
    eq = eq.drop_duplicates(["cusip", "m"])
    p = eq.merge(lk[["cusip", "m", "gvkey"]], on=["cusip", "m"], how="left")
    p["gvkey"] = p["gvkey"].astype("Int64")

    # annual lookup per (gvkey, month)
    keys = p.loc[p["gvkey"].notna(), ["gvkey", "m"]].drop_duplicates()
    keys["GVKEY"] = keys["gvkey"].astype("int64")
    keys = keys[["GVKEY", "m"]].sort_values("m", kind="mergesort")
    res = pd.merge_asof(keys, ann, left_on="m", right_on="avail", by="GVKEY",
                        direction="backward")
    res["be_usd"] = res["be_usd"].where((res["m"] - res["avail"]) <= 11)
    res = res[["GVKEY", "m", "be_usd"]]

    p["GVKEY"] = p["gvkey"].astype("float64")
    res["GVKEY"] = res["GVKEY"].astype("float64")
    p = p.merge(res, on=["GVKEY", "m"], how="left")
    mc = p["mcap"].where(p["mcap"] > 0) / 1000.0
    p["value"] = (p["be_usd"] / mc).astype("float64")
    p.loc[~np.isfinite(p["value"]), "value"] = np.nan

    out = pd.DataFrame({
        "cusip": p["cusip_o"].astype(str),
        "date": pd.to_datetime(p["date"]).astype("datetime64[ns]"),
        "value": p["value"].astype("float64"),
    })
    out.to_parquet("/output/result.parquet", index=False)


main()
