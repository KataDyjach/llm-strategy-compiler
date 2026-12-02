import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["at", "ceq", "lt", "seq", "pstkrv", "pstkl", "pstk"]


def combine(df, extra=()):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["_pri", "_dd", "_ord"], kind="mergesort")
    cols = ITEMS + list(extra)
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["datadate"] = g["_dd"].max()
    return out.reset_index()


def main():
    # annual main
    m = pd.read_parquet(IN + "ccm_annual.parquet",
                        columns=["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS)
    d = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                        columns=["GVKEY", "datadate", "fyear", "curncd", "cogs", "xt"] + ITEMS)
    d1keys = set(d["GVKEY"].unique())
    m = m[~m["GVKEY"].isin(d1keys)]
    cm = combine(m)
    cm["curncd"] = "USD"
    cd = combine(d, extra=["curncd"])
    cd["curncd"] = cd["curncd"].fillna("CAD")
    acc = pd.concat([cm, cd], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet")
    fx = fx[fx["exratm"].notna()].copy()
    fx["ym"] = pd.to_datetime(fx["datadate"]).dt.to_period("M")
    first = fx.groupby(["ym", "tocurm"], sort=False)["exratm"].first()
    fxd = first.to_dict()

    acc["ym"] = acc["datadate"].dt.to_period("M")
    pairs = acc[["ym", "curncd"]].drop_duplicates()
    rates = {}
    for ym, c in zip(pairs["ym"], pairs["curncd"]):
        if c == "USD":
            rates[(ym, c)] = 1.0
        else:
            u = fxd.get((ym, "USD"), np.nan)
            o = fxd.get((ym, c), np.nan)
            rates[(ym, c)] = u / o if (pd.notna(u) and pd.notna(o) and o != 0) else np.nan
    acc["fx"] = [rates[(a, b)] for a, b in zip(acc["ym"], acc["curncd"])]

    pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
    be = acc["seq"].copy()
    be = be.fillna(acc["ceq"] + pref)
    be = be.fillna(acc["at"] - acc["lt"])
    be = be.where(be > 0)
    acc["bev"] = be * acc["fx"]

    acc["avail"] = acc["ym"].astype("int64") + 6  # period ordinal in months
    acc = acc[acc["bev"].notna()] if False else acc
    acc = acc.sort_values(["GVKEY", "avail", "fyear"])
    acc = acc.drop_duplicates(["GVKEY", "avail"], keep="last")
    acc = acc[["GVKEY", "avail", "bev"]].sort_values("avail")

    # panel
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    eq["ym"] = eq["date"].dt.to_period("M").astype("int64")
    lk["ym"] = lk["date"].dt.to_period("M").astype("int64")
    lk = lk.drop_duplicates(["cusip", "ym"])
    eq = eq.drop_duplicates(["cusip", "ym"])
    p = eq.merge(lk[["cusip", "ym", "gvkey"]], on=["cusip", "ym"], how="left")
    p["gvkey"] = p["gvkey"].astype("Int64")

    has = p["gvkey"].notna()
    left = p[has].copy()
    left["GVKEY"] = left["gvkey"].astype("int64")
    left = left.sort_values("ym")
    acc2 = acc.rename(columns={"avail": "ym"}).copy()
    acc2["avail"] = acc2["ym"]
    mg = pd.merge_asof(left, acc2, on="ym", by="GVKEY", direction="backward")
    ok = mg["avail"].notna() & (mg["ym"] <= mg["avail"] + 11)
    mg["bev"] = mg["bev"].where(ok)
    mcap = mg["mcap"] / 1000.0
    mcap = mcap.where(mcap > 0)
    mg["value"] = mg["bev"] / mcap

    p = p.merge(mg[["cusip", "ym", "value"]], on=["cusip", "ym"], how="left")
    out = pd.DataFrame({
        "cusip": p["cusip"].astype(str),
        "date": pd.to_datetime(p["date"]).astype("datetime64[ns]"),
        "value": p["value"].astype("float64").replace([np.inf, -np.inf], np.nan),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
