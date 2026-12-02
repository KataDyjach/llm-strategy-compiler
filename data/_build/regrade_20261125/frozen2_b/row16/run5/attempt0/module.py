import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]


def mon_idx(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


def combine(df, extra=()):
    """Item-by-item combination per GVKEY & fyear."""
    df = df.copy()
    df["_order"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_order"], kind="mergesort")
    cols = ITEMS + list(extra)
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["_dd"] = g["_dd"].max()
    return out.reset_index()


def main():
    acols = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
    d1_a = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols + ["curncd"])

    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    main_c = combine(main_a)
    main_c["cur"] = "USD"
    d1_c = combine(d1_a, extra=["curncd"])
    d1_c["cur"] = d1_c["curncd"].fillna("CAD")
    d1_c = d1_c.drop(columns=["curncd"])
    ann = pd.concat([main_c, d1_c], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["m"] = mon_idx(fx["datadate"])
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack("tocurm")
    ann["m_fy"] = (ann["_dd"].dt.year * 12 + ann["_dd"].dt.month - 1).astype("int64")
    usd = fx["USD"] if "USD" in fx.columns else pd.Series(dtype=float)
    fxv = np.full(len(ann), np.nan)
    for c in ann["cur"].unique():
        mask = (ann["cur"] == c).values
        if c == "USD":
            fxv[mask] = 1.0
        elif c in fx.columns and "USD" in fx.columns:
            rate = usd / fx[c]
            fxv[mask] = ann.loc[mask, "m_fy"].map(rate).values
    ann["fx"] = fxv

    pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
    debt = ann["dlc"].fillna(0) + ann["dltt"].fillna(0)
    debt = debt.where(ann["dlc"].notna() | ann["dltt"].notna())
    net = debt + ann["mib"].fillna(0) + pref - ann["che"] - ann["invt"].fillna(0)
    ann["net_usd"] = net * ann["fx"]
    ann["avail"] = ann["m_fy"] + 6
    ann = ann[["GVKEY", "fyear", "avail", "net_usd"]]

    # expand to usable months
    parts = []
    for k in range(12):
        t = ann.copy()
        t["m"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "m", "avail", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")[["GVKEY", "m", "net_usd"]]

    # panel
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["m"] = mon_idx(link["date"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = mon_idx(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"])[["cusip", "m", "mcap"]]
    link = link.drop_duplicates(["cusip", "m"])

    p = link.merge(eq, on=["cusip", "m"], how="left")
    p["GVKEY"] = p["gvkey"].astype("float64")
    ex["GVKEY"] = ex["GVKEY"].astype("float64")
    p = p.merge(ex, on=["GVKEY", "m"], how="left")

    mc = p["mcap"].astype("float64") / 1000.0
    mc = mc.where(p["mcap"].notna() & (p["mcap"] != 0))
    val = (mc + p["net_usd"]) / mc
    val = val.replace([np.inf, -np.inf], np.nan)

    dates = (pd.to_datetime(
        {"year": p["m"] // 12, "month": p["m"] % 12 + 1, "day": 1}
    ) + pd.offsets.MonthEnd(0))
    res = pd.DataFrame({
        "cusip": p["cusip"].astype(str),
        "date": dates.astype("datetime64[ns]"),
        "value": val.astype("float64"),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
