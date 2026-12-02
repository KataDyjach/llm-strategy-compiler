import numpy as np
import pandas as pd

IN = "/inputs/"
items = ["at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq", "cogs", "xt"]


def per(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


def combine(df, has_cur):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    cols = [c for c in items if c != "cogs" and c != "xt"]
    if has_cur:
        cols = cols + ["curncd"]
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["_dd"] = g["_dd"].max()
    out = out.reset_index()
    if has_cur:
        out["curncd"] = out["curncd"].fillna("CAD")
    else:
        out["curncd"] = "USD"
    return out


def main():
    ann_cols = ["GVKEY", "datadate", "fyear"] + items
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=ann_cols)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=ann_cols + ["curncd"])
    d1_keys = set(d1["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    rec = pd.concat([combine(main_a, False), combine(d1, True)], ignore_index=True)

    pref = rec["pstkrv"].combine_first(rec["pstkl"]).combine_first(rec["pstk"]).fillna(0.0)
    be = rec["seq"].combine_first(rec["ceq"] + pref).combine_first(rec["at"] - rec["lt"])
    be = be.where(be > 0)
    rec["be"] = be
    rec["fye"] = (rec["_dd"].dt.year * 12 + rec["_dd"].dt.month - 1).astype("int64")

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["p"] = per(fx["datadate"])
    fx = fx.drop_duplicates(["p", "tocurm"], keep="first")
    piv = fx.pivot(index="p", columns="tocurm", values="exratm")
    usd = piv["USD"] if "USD" in piv.columns else pd.Series(dtype=float)
    fxv = []
    for cur, p in zip(rec["curncd"].values, rec["fye"].values):
        if cur == "USD":
            fxv.append(1.0)
        elif cur in piv.columns and p in piv.index and not pd.isna(usd.get(p, np.nan)):
            c = piv.at[p, cur]
            fxv.append(usd[p] / c if not pd.isna(c) and c != 0 else np.nan)
        else:
            fxv.append(np.nan)
    rec["fx"] = fxv
    rec["beusd"] = rec["be"] * rec["fx"]
    rec["avail"] = rec["fye"] + 6
    rec = rec[["GVKEY", "fyear", "avail", "beusd"]]

    # expand to eligible months
    parts = []
    for k in range(12):
        t = rec.copy()
        t["m"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "m", "avail", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")
    ex = ex[["GVKEY", "m", "beusd"]]

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["m"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype("int64")
    link = link.drop_duplicates(["cusip", "m"], keep="first")
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = (eq["date"].dt.year * 12 + eq["date"].dt.month - 1).astype("int64")
    eq = eq.drop_duplicates(["cusip", "m"], keep="first")[["cusip", "m", "mcap"]]

    df = link.merge(eq, on=["cusip", "m"], how="left")
    df["GVKEY"] = df["gvkey"].astype("float64")
    ex["GVKEY"] = ex["GVKEY"].astype("float64")
    df = df.merge(ex, on=["GVKEY", "m"], how="left")
    mc = df["mcap"] / 1000.0
    mc = mc.where(mc > 0)
    df["value"] = (df["beusd"] / mc).astype("float64")
    df.loc[df["gvkey"].isna(), "value"] = np.nan
    df["value"] = df["value"].replace([np.inf, -np.inf], np.nan)

    yr = df["m"] // 12
    mo = df["m"] % 12 + 1
    start = pd.to_datetime(dict(year=yr, month=mo, day=1))
    df["date"] = (start + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    res = df[["cusip", "date", "value"]]
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
