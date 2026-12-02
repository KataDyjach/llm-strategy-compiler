import numpy as np
import pandas as pd

INP = "/inputs/"
ITEMS = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv", "cogs", "xt"]


def mi(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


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
    out = out.reset_index()
    if not has_cur:
        out["curncd"] = "USD"
    else:
        out["curncd"] = out["curncd"].fillna("CAD")
    return out


def main():
    use = ["GVKEY", "datadate", "fyear"] + ITEMS
    main_a = pd.read_parquet(INP + "ccm_annual.parquet", columns=use)
    d1_a = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=use + ["curncd"])
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    ann = pd.concat([combine(main_a, False), combine(d1_a, True)], ignore_index=True)

    # FX
    fx = pd.read_parquet(INP + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["m"] = mi(fx["datadate"])
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().reset_index()
    usd = fx[fx["tocurm"] == "USD"].set_index("m")["exratm"]

    ann["dm"] = (ann["_dd"].dt.year * 12 + ann["_dd"].dt.month - 1).astype("int64")
    fxc = fx.rename(columns={"tocurm": "curncd", "exratm": "gbp_c", "m": "dm"})
    ann = ann.merge(fxc, on=["dm", "curncd"], how="left")
    ann["gbp_usd"] = ann["dm"].map(usd)
    ann["fx"] = ann["gbp_usd"] / ann["gbp_c"]
    ann.loc[ann["curncd"] == "USD", "fx"] = 1.0

    # amount
    dlc, dltt = ann["dlc"], ann["dltt"]
    debt = np.where(dlc.notna() & dltt.notna(), dlc + dltt,
                    np.where(dlc.notna(), dlc, dltt))
    pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
    amt = (pd.Series(debt, index=ann.index) + ann["mib"].fillna(0.0) + pref
           - ann["che"] - ann["invt"].fillna(0.0)) * ann["fx"]
    ann["amt"] = amt

    ann["avail"] = ann["dm"] + 6
    rec = ann[["GVKEY", "fyear", "avail", "amt"]].copy()
    rec = rec.rename(columns={"GVKEY": "gvkey"})
    rep = pd.concat([rec.assign(m=rec["avail"] + k) for k in range(12)], ignore_index=True)
    rep = rep.sort_values(["gvkey", "m", "avail", "fyear"], ascending=[True, True, False, False], kind="mergesort")
    rep = rep.drop_duplicates(["gvkey", "m"])[["gvkey", "m", "amt"]]

    # panel
    lk = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = mi(lk["date"])
    lk = lk.drop_duplicates(["cusip", "m"])[["cusip", "m", "gvkey"]]
    eq = pd.read_parquet(INP + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = mi(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"])
    p = eq.merge(lk, on=["cusip", "m"], how="left")
    p["gvkey"] = p["gvkey"].astype("Int64")
    rep["gvkey"] = rep["gvkey"].astype("Int64")
    p = p.merge(rep, on=["gvkey", "m"], how="left")

    mc = p["mcap"].astype(float) / 1000.0
    val = (mc + p["amt"]) / mc
    val = val.where(p["mcap"].notna() & (p["mcap"] > 0))
    res = pd.DataFrame({
        "cusip": p["cusip"].astype(str),
        "date": pd.to_datetime(p["date"]).astype("datetime64[ns]"),
        "value": val.astype("float64").replace([np.inf, -np.inf], np.nan),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
