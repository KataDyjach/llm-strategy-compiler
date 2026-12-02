import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq"]


def combine(df, has_cur):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    cols = ITEMS + (["curncd"] if has_cur else [])
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["_dd"] = g["_dd"].max()
    return out.reset_index()


def main():
    ann_cols = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    a_main = pd.read_parquet(IN + "ccm_annual.parquet", columns=ann_cols)
    a_d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=ann_cols + ["curncd"])
    d1keys = set(a_d1["GVKEY"].unique())
    a_main = a_main[~a_main["GVKEY"].isin(d1keys)]
    cm = combine(a_main, False)
    cm["curncd"] = "USD"
    cd = combine(a_d1, True)
    cd["curncd"] = cd["curncd"].fillna("CAD")
    acc = pd.concat([cm, cd], ignore_index=True)

    pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
    be = acc["seq"].fillna(acc["ceq"] + pref).fillna(acc["at"] - acc["lt"])
    be = be.where(be > 0)
    acc["be"] = be
    acc["fmon"] = acc["_dd"].dt.year * 12 + acc["_dd"].dt.month - 1

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    d = pd.to_datetime(fx["datadate"])
    fx["m"] = d.dt.year * 12 + d.dt.month - 1
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack()
    usd = fx["USD"]
    rate = {}
    for c in acc["curncd"].dropna().unique():
        if c == "USD":
            continue
        if c == "GBP":
            r = usd
        elif c in fx.columns:
            r = usd / fx[c]
        else:
            r = pd.Series(dtype=float)
        rate[c] = r
    fxv = np.full(len(acc), np.nan)
    cur = acc["curncd"].values
    fm = acc["fmon"].values
    for c, r in rate.items():
        mask = cur == c
        if mask.any():
            fxv[mask] = pd.Series(fm[mask]).map(r).values
    fxv[cur == "USD"] = 1.0
    acc["fx"] = fxv
    acc["bem"] = acc["be"] * acc["fx"]

    acc = acc[acc["bem"].notna()]
    # expand to usable months
    acc["start"] = acc["fmon"] + 6
    parts = []
    for k in range(12):
        t = acc[["GVKEY", "fyear", "start", "bem"]].copy()
        t["mon"] = t["start"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    # note: records with missing BE still count as newest; handle by keeping them
    return acc, ex


def run():
    acc_all, _ = main()  # placeholder to reuse the pipeline pieces
    return acc_all


def final():
    # rebuild without dropping missing-BE records (they supersede older records)
    ann_cols = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    a_main = pd.read_parquet(IN + "ccm_annual.parquet", columns=ann_cols)
    a_d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=ann_cols + ["curncd"])
    d1keys = set(a_d1["GVKEY"].unique())
    a_main = a_main[~a_main["GVKEY"].isin(d1keys)]
    cm = combine(a_main, False)
    cm["curncd"] = "USD"
    cd = combine(a_d1, True)
    cd["curncd"] = cd["curncd"].fillna("CAD")
    acc = pd.concat([cm, cd], ignore_index=True)

    pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
    be = acc["seq"].fillna(acc["ceq"] + pref).fillna(acc["at"] - acc["lt"])
    acc["be"] = be.where(be > 0)
    acc["fmon"] = acc["_dd"].dt.year * 12 + acc["_dd"].dt.month - 1

    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    d = pd.to_datetime(fx["datadate"])
    fx["m"] = d.dt.year * 12 + d.dt.month - 1
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack()
    usd = fx["USD"] if "USD" in fx.columns else pd.Series(dtype=float)
    cur = acc["curncd"].values
    fm = acc["fmon"].values
    fxv = np.full(len(acc), np.nan)
    for c in pd.unique(cur):
        mask = cur == c
        if c == "USD":
            fxv[mask] = 1.0
        elif c == "GBP":
            fxv[mask] = pd.Series(fm[mask]).map(usd).values
        elif c in fx.columns:
            fxv[mask] = pd.Series(fm[mask]).map(usd / fx[c]).values
    acc["bem"] = acc["be"].values * fxv

    acc["start"] = acc["fmon"] + 6
    parts = []
    base = acc[["GVKEY", "fyear", "start", "bem"]]
    for k in range(12):
        t = base.copy()
        t["mon"] = t["start"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    # latest availability first; ties -> later fiscal year
    ex = ex.sort_values(["GVKEY", "mon", "start", "fyear"], ascending=[True, True, False, False])
    ex = ex.drop_duplicates(["GVKEY", "mon"], keep="first")
    ex = ex[["GVKEY", "mon", "bem"]]

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    link["mon"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
    eq["mon"] = eq["date"].dt.year * 12 + eq["date"].dt.month - 1
    link = link.drop_duplicates(["cusip", "mon"])
    eq = eq.drop_duplicates(["cusip", "mon"])[["cusip", "mon", "mcap"]]

    df = link.merge(eq, on=["cusip", "mon"], how="left")
    df["GVKEY"] = df["gvkey"].astype("Int64")
    has = df["GVKEY"].notna()
    df["GVKEY"] = df["GVKEY"].fillna(-1).astype("int64")
    df = df.merge(ex, on=["GVKEY", "mon"], how="left")
    mc = df["mcap"] / 1000.0
    mc = mc.where(mc > 0)
    val = df["bem"] / mc
    val = val.where(has)
    val = val.replace([np.inf, -np.inf], np.nan)

    y = df["mon"] // 12
    m = df["mon"] % 12 + 1
    dt = pd.to_datetime(dict(year=y, month=m, day=1)) + pd.offsets.MonthEnd(0)
    out = pd.DataFrame({"cusip": df["cusip"].astype(str),
                        "date": dt.astype("datetime64[ns]"),
                        "value": val.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


if __name__ == "__main__":
    final()
