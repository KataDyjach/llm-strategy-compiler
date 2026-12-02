import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq", "cogs", "xt"]


def combine(df, extra=()):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"])
    df["_rank"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["_rank", "dd", "_ord"], kind="mergesort")
    cols = ITEMS + list(extra)
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["dd"] = g["dd"].max()
    return out.reset_index()


def main():
    ann_cols = ["GVKEY", "datadate", "fyear"] + ITEMS
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=ann_cols)
    d1_a = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=ann_cols + ["curncd"])
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    m = combine(main_a)
    m["curncd"] = "USD"
    d = combine(d1_a, extra=["curncd"])
    ann = pd.concat([m, d], ignore_index=True)

    pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
    be = ann["seq"].copy()
    be = be.fillna(ann["ceq"] + pref)
    be = be.fillna(ann["at"] - ann["lt"])
    be = be.where(be > 0)
    ann["be"] = be

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["ym"] = fx["datadate"].str[:7]
    fx = fx.groupby(["ym", "tocurm"], sort=False)["exratm"].first()
    fxd = fx.to_dict()
    ann["ym"] = ann["dd"].dt.strftime("%Y-%m")

    def getfx(ym, c):
        if c == "USD":
            return 1.0
        if c is None or (isinstance(c, float) and np.isnan(c)):
            return np.nan
        u = fxd.get((ym, "USD"))
        x = fxd.get((ym, c))
        if u is None or x is None or x == 0:
            return np.nan
        return u / x

    cache = {}
    vals = []
    for ym, c in zip(ann["ym"], ann["curncd"]):
        k = (ym, c)
        if k not in cache:
            cache[k] = getfx(ym, c)
        vals.append(cache[k])
    ann["fx"] = vals
    ann["bev"] = ann["be"] * ann["fx"]
    ann["dm"] = ann["dd"].dt.year * 12 + ann["dd"].dt.month - 1

    # expand to usable months
    parts = []
    base = ann[["GVKEY", "dm", "fyear", "bev"]]
    for j in range(6, 18):
        t = base.copy()
        t["k"] = t["dm"] + j
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "k", "dm", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "k"], keep="last")
    ex = ex[["GVKEY", "k", "bev"]]

    # bonds
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
    eq["k"] = eq["date"].dt.year * 12 + eq["date"].dt.month - 1
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["k"] = pd.to_datetime(lk["date"]).dt.year * 12 + pd.to_datetime(lk["date"]).dt.month - 1
    lk = lk[["cusip", "k", "gvkey"]].drop_duplicates(["cusip", "k"])
    df = eq.merge(lk, on=["cusip", "k"], how="left")
    df["GVKEY"] = df["gvkey"].astype("Int64")
    df = df.drop(columns=["gvkey"])
    ex["GVKEY"] = ex["GVKEY"].astype("Int64")
    df = df.merge(ex, on=["GVKEY", "k"], how="left")
    mc = df["mcap"] / 1000.0
    mc = mc.where(mc > 0)
    df["value"] = (df["bev"] / mc).astype("float64")
    df = df.drop_duplicates(["cusip", "date"])
    res = df[["cusip", "date", "value"]]
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
