import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]


def combine(df, has_cur):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    cols = ITEMS + (["curncd"] if has_cur else [])
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["dd"] = g["_dd"].max()
    out = out.reset_index()
    if not has_cur:
        out["curncd"] = "USD"
    return out


def main():
    cols_m = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols_m)
    d1_a = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols_m + ["curncd"])
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    acc = pd.concat([combine(main_a, False), combine(d1_a, True)], ignore_index=True)
    acc["curncd"] = acc["curncd"].fillna("CAD")  # D1 file reports in CAD

    # FX at fiscal period end month
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["ym"] = pd.to_datetime(fx["datadate"]).dt.to_period("M")
    fx = fx.groupby(["ym", "tocurm"], sort=False)["exratm"].first().unstack("tocurm")
    acc["ym"] = acc["dd"].dt.to_period("M")
    usd = fx["USD"].reindex(acc["ym"]).to_numpy() if "USD" in fx else np.full(len(acc), np.nan)
    fxr = np.full(len(acc), np.nan)
    cur = acc["curncd"].to_numpy()
    for c in np.unique(cur):
        m = cur == c
        if c == "USD":
            fxr[m] = 1.0
        else:
            if c in fx.columns:
                q = fx[c].reindex(acc["ym"][m]).to_numpy()
                fxr[m] = usd[m] / q
    acc["fx"] = fxr

    pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
    debt = acc["dlc"].add(acc["dltt"], fill_value=np.nan)
    debt = np.where(acc["dlc"].notna() & acc["dltt"].notna(), acc["dlc"] + acc["dltt"],
                    np.where(acc["dlc"].notna(), acc["dlc"], acc["dltt"]))
    net = debt + acc["mib"].fillna(0.0) + pref - acc["che"] - acc["invt"].fillna(0.0)
    acc["net_usd"] = net * acc["fx"]

    acc["m0"] = acc["dd"].dt.year * 12 + acc["dd"].dt.month - 1
    acc = acc[["GVKEY", "fyear", "dd", "m0", "net_usd"]]
    rows = []
    for k in range(6, 18):
        t = acc.copy()
        t["M"] = t["m0"] + k
        rows.append(t)
    exp = pd.concat(rows, ignore_index=True)
    exp = exp.sort_values(["GVKEY", "M", "dd", "fyear"], kind="mergesort")
    exp = exp.drop_duplicates(["GVKEY", "M"], keep="last")[["GVKEY", "M", "net_usd"]]

    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["date"] = pd.to_datetime(eq["date"]).dt.to_period("M").dt.to_timestamp("M").dt.normalize()
    eq["M"] = eq["date"].dt.year * 12 + eq["date"].dt.month - 1

    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["M"] = pd.to_datetime(lk["date"]).dt.year * 12 + pd.to_datetime(lk["date"]).dt.month - 1
    lk = lk[["cusip", "M", "gvkey"]].drop_duplicates(["cusip", "M"])

    eq = eq.drop_duplicates(["cusip", "date"])
    df = eq.merge(lk, on=["cusip", "M"], how="left")
    df["GVKEY"] = df["gvkey"]
    df = df.merge(exp, on=["GVKEY", "M"], how="left")
    E = df["mcap"] / 1000.0
    E = E.where(E > 0)
    val = (E + df["net_usd"]) / E
    val = val.replace([np.inf, -np.inf], np.nan)
    res = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"].astype("datetime64[ns]"),
                        "value": val.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
