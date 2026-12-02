import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq"]


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["_pri", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[ITEMS].first()  # first non-null in sorted order
    out["datadate"] = g["_dd"].max()
    return out.reset_index()


def main():
    # annual families
    main_a = pd.read_parquet(IN + "ccm_annual.parquet",
                             columns=["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                         columns=["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS)
    d1_keys = set(d1["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    cm = combine(main_a)
    cm["cur"] = "USD"
    cd = combine(d1)
    cd["cur"] = "CAD"  # D1 file holds Canadian-dollar reporters
    rec = pd.concat([cm, cd], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()]
    fx["m"] = pd.to_datetime(fx["datadate"]).dt.year * 12 + pd.to_datetime(fx["datadate"]).dt.month - 1
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack()
    rec["m_end"] = rec["datadate"].dt.year * 12 + rec["datadate"].dt.month - 1
    usd = fx["USD"] if "USD" in fx.columns else pd.Series(dtype=float)
    fxrate = np.ones(len(rec))
    for c in rec["cur"].unique():
        if c == "USD":
            continue
        mask = (rec["cur"] == c).values
        if c in fx.columns and "USD" in fx.columns:
            r = (fx["USD"] / fx[c])
            fxrate[mask] = rec.loc[mask, "m_end"].map(r).values
        else:
            fxrate[mask] = np.nan
    rec["fx"] = fxrate

    # book equity
    pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
    be = rec["seq"].copy()
    be = be.fillna(rec["ceq"] + pref)
    be = be.fillna(rec["at"] - rec["lt"])
    be = be.where(be > 0)
    rec["be_usd"] = be * rec["fx"]
    rec["avail"] = rec["m_end"] + 6
    rec = rec[["GVKEY", "fyear", "avail", "be_usd"]]
    rec = rec.sort_values(["GVKEY", "avail", "fyear"])
    rec = rec.drop_duplicates(["GVKEY", "avail"], keep="last")
    rec = rec.rename(columns={"GVKEY": "gvkey"})

    # bond-month panel
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["date"] = pd.to_datetime(eq["date"])
    eq["m"] = eq["date"].dt.year * 12 + eq["date"].dt.month - 1
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["date"] = pd.to_datetime(lk["date"])
    lk["m"] = lk["date"].dt.year * 12 + lk["date"].dt.month - 1
    lk = lk.drop_duplicates(["cusip", "m"])[["cusip", "m", "gvkey"]]
    eq = eq.drop_duplicates(["cusip", "m"])
    p = eq.merge(lk, on=["cusip", "m"], how="left")
    p["gvkey"] = p["gvkey"].astype("Int64")

    has = p["gvkey"].notna()
    q = p.loc[has, ["gvkey", "m"]].drop_duplicates()
    q["gvkey"] = q["gvkey"].astype("int64")
    rec["gvkey"] = rec["gvkey"].astype("int64")
    q = q.sort_values("m")
    r = rec.sort_values("avail")
    mg = pd.merge_asof(q, r, left_on="m", right_on="avail", by="gvkey", direction="backward")
    mg.loc[(mg["m"] - mg["avail"]) > 11, "be_usd"] = np.nan
    mg = mg[["gvkey", "m", "be_usd"]]

    p["gk"] = p["gvkey"].astype("float64")
    mg["gk"] = mg["gvkey"].astype("float64")
    p = p.merge(mg[["gk", "m", "be_usd"]], on=["gk", "m"], how="left")
    mc = p["mcap"] / 1000.0
    mc = mc.where(mc > 0)
    val = p["be_usd"] / mc
    val = val.replace([np.inf, -np.inf], np.nan)
    out = pd.DataFrame({"cusip": p["cusip"].astype(str),
                        "date": p["date"].astype("datetime64[ns]"),
                        "value": val.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
