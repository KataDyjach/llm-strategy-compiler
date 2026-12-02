import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]


def combine(df, has_cur):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["datadate"] = pd.to_datetime(df["datadate"])
    pr = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_pr"] = pr
    df = df.sort_values(["_pr", "datadate", "_ord"], kind="mergesort")
    cols = ITEMS + (["curncd"] if has_cur else [])
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["datadate"] = g["datadate"].max()
    return out.reset_index()


def main():
    usecols = ["GVKEY", "fyear", "datadate", "cogs", "xt"] + ITEMS
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=usecols)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=usecols + ["curncd"])
    d1_keys = set(d1["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    cm = combine(main_a, False)
    cm["curncd"] = "USD"
    cd = combine(d1, True)
    cd["curncd"] = cd["curncd"].fillna("CAD")
    ann = pd.concat([cm, cd], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["ym"] = pd.to_datetime(fx["datadate"]).dt.to_period("M")
    fx = fx[fx["exratm"].notna()]
    fx = fx.groupby(["ym", "tocurm"], sort=False)["exratm"].first()
    fxd = fx.unstack("tocurm") if True else None
    ann["ym"] = ann["datadate"].dt.to_period("M")
    usd = ann["ym"].map(fxd["USD"]) if "USD" in fxd.columns else np.nan
    cur_rate = np.full(len(ann), np.nan)
    for c in ann["curncd"].dropna().unique():
        m = (ann["curncd"] == c).values
        if c == "USD":
            cur_rate[m] = 1.0
        elif c in fxd.columns:
            cur_rate[m] = (usd[m] / ann.loc[m, "ym"].map(fxd[c])).values
    ann["fx"] = cur_rate

    pref = ann["pstkrv"].combine_first(ann["pstkl"]).combine_first(ann["pstk"]).fillna(0.0)
    debt = ann[["dlc", "dltt"]].sum(axis=1, min_count=1)
    net = debt + ann["mib"].fillna(0) + pref - ann["che"] - ann["invt"].fillna(0)
    ann["net_usd"] = net * ann["fx"]

    # expand availability windows
    ann["avail"] = ann["ym"] + 6
    parts = []
    base = ann[["GVKEY", "fyear", "avail", "net_usd"]]
    for k in range(12):
        t = base.copy()
        t["p"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex["av_i"] = ex["avail"].astype("int64") if False else ex["avail"].map(lambda x: x.ordinal)
    ex = ex.sort_values(["GVKEY", "p", "av_i", "fyear"])
    ex = ex.drop_duplicates(["GVKEY", "p"], keep="last")
    ex = ex[["GVKEY", "p", "net_usd"]]

    # panel
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["p"] = link["date"].dt.to_period("M")
    link = link.drop_duplicates(["cusip", "p"])[["cusip", "p", "gvkey"]]
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["p"] = eq["date"].dt.to_period("M")
    eq["date"] = eq["p"].dt.to_timestamp(how="end").dt.normalize()
    eq = eq.drop_duplicates(["cusip", "p"])
    df = eq.merge(link, on=["cusip", "p"], how="left")
    df["GVKEY"] = df["gvkey"].astype("float64")
    ex["GVKEY"] = ex["GVKEY"].astype("float64")
    df = df.merge(ex, on=["GVKEY", "p"], how="left")
    mc = df["mcap"] / 1000.0
    mc = mc.where(mc.notna() & (mc != 0))
    val = (mc + df["net_usd"]) / mc
    val = val.replace([np.inf, -np.inf], np.nan)
    res = pd.DataFrame({"cusip": df["cusip"].astype(str),
                        "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
                        "value": val.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
