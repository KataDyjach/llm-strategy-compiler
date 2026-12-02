import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]


def mi(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


def combine(df, extra=()):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    cols = ITEMS + list(extra)
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["_dd"] = g["_dd"].max()
    return out.reset_index()


def main():
    # annual records
    cols_main = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    am = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols_main)
    ad = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols_main + ["curncd"])
    d1keys = set(ad["GVKEY"].unique())
    am = am[~am["GVKEY"].isin(d1keys)]
    cm = combine(am)
    cm["cur"] = "USD"
    cd = combine(ad, extra=["curncd"])
    cd["cur"] = cd["curncd"].fillna("CAD")
    cd = cd.drop(columns=["curncd"])
    rec = pd.concat([cm, cd], ignore_index=True)

    # fx
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["m"] = mi(fx["datadate"])
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack()
    rec["fm"] = (rec["_dd"].dt.year * 12 + rec["_dd"].dt.month - 1).astype("int64")
    usd = fx["USD"].reindex(rec["fm"]).to_numpy() if "USD" in fx.columns else np.full(len(rec), np.nan)
    fxv = np.full(len(rec), np.nan)
    cur = rec["cur"].to_numpy()
    for c in np.unique(cur):
        mask = cur == c
        if c == "USD":
            fxv[mask] = 1.0
        elif c in fx.columns:
            den = fx[c].reindex(rec["fm"][mask]).to_numpy()
            fxv[mask] = usd[mask] / den
    rec["fx"] = fxv

    pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
    debt = rec["dlc"].add(rec["dltt"], fill_value=np.nan)
    debt = np.where(rec["dlc"].notna() & rec["dltt"].notna(), rec["dlc"] + rec["dltt"],
                    np.where(rec["dlc"].notna(), rec["dlc"], rec["dltt"]))
    adj = debt + rec["mib"].fillna(0.0) + pref - rec["che"] - rec["invt"].fillna(0.0)
    rec["adj"] = adj * rec["fx"]
    rec["avail"] = rec["fm"] + 6
    rec = rec[["GVKEY", "fyear", "avail", "adj"]]

    # expand to usable months
    parts = []
    for k in range(12):
        t = rec.copy()
        t["m"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "m", "avail", "fyear"], kind="mergesort")
    ex = ex.groupby(["GVKEY", "m"], sort=False).tail(1)[["GVKEY", "m", "adj"]]

    # bond panel
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = mi(lk["date"])
    lk = lk.drop_duplicates(["cusip", "m"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = mi(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"])[["cusip", "m", "mcap"]]

    df = lk.merge(eq, on=["cusip", "m"], how="left")
    df["GVKEY"] = df["gvkey"].astype("Int64")
    ex["GVKEY"] = ex["GVKEY"].astype("Int64")
    df = df.merge(ex, on=["GVKEY", "m"], how="left")

    mc = df["mcap"].astype(float) / 1000.0
    mc = mc.where(mc > 0)
    val = (mc + df["adj"]) / mc
    val = val.where(df["gvkey"].notna())
    val = val.replace([np.inf, -np.inf], np.nan)

    dates = (pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)).astype("datetime64[ms]")
    out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": dates,
                        "value": val.astype("float64").to_numpy()})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
