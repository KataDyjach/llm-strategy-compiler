import pandas as pd
import numpy as np

IN = "/inputs/"
ITEMS = ["at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq", "cogs", "xt"]


def midx(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


def combine(df, has_cur):
    df = df.copy()
    df["order"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"])
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "dd", "order"], kind="mergesort")
    cols = ["at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq"]
    if has_cur:
        cols = cols + ["curncd"]
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["dd"] = g["dd"].max()
    out = out.reset_index()
    if not has_cur:
        out["curncd"] = "USD"
    else:
        out["curncd"] = out["curncd"].fillna("CAD")
    return out


def main():
    cols = ["GVKEY", "datadate", "fyear", "at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq", "cogs", "xt"]
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    d1_keys = set(d1["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    acc = pd.concat([combine(main_a, False), combine(d1, True)], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["m"] = midx(fx["datadate"])
    fx = fx[fx["exratm"].notna()]
    fxf = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack("tocurm")
    acc["m_fy"] = (acc["dd"].dt.year * 12 + acc["dd"].dt.month - 1).astype("int64")
    usd = fxf["USD"] if "USD" in fxf.columns else pd.Series(dtype=float)
    fxv = np.full(len(acc), np.nan)
    for c in acc["curncd"].unique():
        mask = (acc["curncd"] == c).values
        if c == "USD":
            fxv[mask] = 1.0
        elif c in fxf.columns:
            mm = acc.loc[mask, "m_fy"]
            u = usd.reindex(mm.values).values
            cc = fxf[c].reindex(mm.values).values
            fxv[mask] = u / cc
    acc["fx"] = fxv

    pref = acc["pstkrv"].combine_first(acc["pstkl"]).combine_first(acc["pstk"]).fillna(0.0)
    be = acc["seq"].copy()
    be = be.combine_first(acc["ceq"] + pref)
    be = be.combine_first(acc["at"] - acc["lt"])
    be = be.where(be > 0)
    acc["bev"] = be * acc["fx"]
    acc["avail"] = acc["m_fy"] + 6
    acc = acc[["GVKEY", "fyear", "avail", "bev"]]
    acc = acc.sort_values(["GVKEY", "avail", "fyear"])
    acc = acc.drop_duplicates(["GVKEY", "avail"], keep="last")
    acc = acc.rename(columns={"GVKEY": "gvkey"})
    acc["gvkey"] = acc["gvkey"].astype("int64")

    # panel
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["t"] = midx(link["date"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["t"] = midx(eq["date"])
    eq["me_date"] = eq["date"]
    eq = eq.drop_duplicates(["cusip", "t"], keep="first")
    link = link.drop_duplicates(["cusip", "t"], keep="first")
    p = link[["cusip", "t", "gvkey"]].merge(eq[["cusip", "t", "mcap", "me_date"]], on=["cusip", "t"], how="left")
    p["date_out"] = (pd.to_datetime((p["t"] // 12).astype(str) + "-" + (p["t"] % 12 + 1).astype(str).str.zfill(2) + "-01")
                     + pd.offsets.MonthEnd(0))

    p["bev"] = np.nan
    has = p["gvkey"].notna()
    left = p.loc[has, ["t", "gvkey"]].copy()
    left["gvkey"] = left["gvkey"].astype("int64")
    left["pos"] = np.where(has)[0]
    left = left.sort_values("t")
    right = acc.sort_values("avail")
    m = pd.merge_asof(left, right, left_on="t", right_on="avail", by="gvkey", direction="backward")
    ok = (m["t"] <= m["avail"] + 11) & m["bev"].notna()
    vals = np.where(ok, m["bev"], np.nan)
    bev = np.full(len(p), np.nan)
    bev[m["pos"].values] = vals
    p["bev"] = bev

    mc = p["mcap"] / 1000.0
    mc = mc.where(mc > 0)
    p["value"] = (p["bev"] / mc).astype("float64")
    p["value"] = p["value"].replace([np.inf, -np.inf], np.nan)

    res = pd.DataFrame({"cusip": p["cusip"].astype(str), "date": p["date_out"].astype("datetime64[ns]"),
                        "value": p["value"].astype("float64")})
    res = res.drop_duplicates(["cusip", "date"], keep="first")
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
