import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]


def midx(s):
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
    use = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=use)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=use + ["curncd"])
    d1_keys = set(d1["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    rec = pd.concat([combine(main_a, False), combine(d1, True)], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["m"] = midx(fx["datadate"])
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().reset_index()
    usd = fx[fx["tocurm"] == "USD"].set_index("m")["exratm"]
    rec["fm"] = midx(rec["_dd"])
    rec["usdq"] = rec["fm"].map(usd)
    fxc = fx.set_index(["m", "tocurm"])["exratm"]
    idx = pd.MultiIndex.from_arrays([rec["fm"], rec["curncd"]])
    cq = pd.Series(fxc.reindex(idx).values, index=rec.index)
    rec["fx"] = np.where(rec["curncd"] == "USD", 1.0, rec["usdq"] / cq)

    pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
    debt = np.where(rec["dlc"].notna() & rec["dltt"].notna(), rec["dlc"] + rec["dltt"],
                    np.where(rec["dlc"].notna(), rec["dlc"], rec["dltt"]))
    net = debt + rec["mib"].fillna(0.0) + pref - rec["che"] - rec["invt"].fillna(0.0)
    rec["net_usd"] = net * rec["fx"]
    rec["m0"] = rec["fm"] + 6

    # expand to usable months
    parts = []
    base = rec[["GVKEY", "fyear", "m0", "net_usd"]]
    for k in range(12):
        t = base.copy()
        t["m"] = t["m0"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "m", "m0", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")[["GVKEY", "m", "net_usd"]]

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["m"] = midx(link["date"])
    link["date"] = (pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    link["gvkey"] = link["gvkey"].astype("Int64")
    link = link.drop_duplicates(["cusip", "m"])

    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = midx(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"])[["cusip", "m", "mcap"]]

    df = link.merge(eq, on=["cusip", "m"], how="left")
    df["GVKEY"] = df["gvkey"].astype("float64")
    ex["GVKEY"] = ex["GVKEY"].astype("float64")
    df = df.merge(ex, on=["GVKEY", "m"], how="left")

    E = df["mcap"] / 1000.0
    E = E.where(E > 0)
    val = (E + df["net_usd"]) / E
    val = val.replace([np.inf, -np.inf], np.nan)
    out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"],
                        "value": val.astype("float64")})
    out.to_parquet("/output/result.parquet", index=False)


main()
