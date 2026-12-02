import numpy as np
import pandas as pd
import os

IN = "/inputs/"


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    cg = df["cogs"].notna()
    xt = df["xt"].notna()
    df["_pri"] = np.where(cg, 0, np.where(xt, 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "datadate", "_ord"], kind="mergesort")
    items = [c for c in ["dlc", "dltt", "curncd"] if c in df.columns]
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[items].first()
    out["datadate"] = g["datadate"].max()
    return out.reset_index()


def fx_table():
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()]
    first = fx.groupby(["datadate", "tocurm"], sort=False)["exratm"].first()
    return first.to_dict()


def build_records(df, fxd, has_cur):
    c = combine(df)
    if has_cur:
        cur = c["curncd"].fillna("CAD")
    else:
        cur = pd.Series("USD", index=c.index)
    rates = []
    for d, cc in zip(c["datadate"].values, cur.values):
        if cc == "USD":
            rates.append(1.0)
        else:
            u = fxd.get((d, "USD"))
            o = fxd.get((d, cc))
            if u is None or o is None or o == 0:
                rates.append(np.nan)
            else:
                rates.append(u / o)
    c["fx"] = rates
    dlc, dltt = c["dlc"], c["dltt"]
    s = dlc.fillna(0) + dltt.fillna(0)
    s = s.where(dlc.notna() | dltt.notna())
    c["debt"] = s * c["fx"]
    dd = pd.to_datetime(c["datadate"])
    c["avail"] = dd.dt.year * 12 + dd.dt.month - 1 + 6
    return c[["GVKEY", "fyear", "avail", "debt"]]


def main():
    fxd = fx_table()
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    d1_keys = set(d1["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    rec = pd.concat([build_records(main_a, fxd, False), build_records(d1, fxd, True)],
                    ignore_index=True)

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["mon"] = d.dt.year * 12 + d.dt.month - 1
    link["outdate"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    link["gv"] = link["gvkey"].astype("Int64")
    link["_i"] = np.arange(len(link))

    valid = link[link["gv"].notna()][["_i", "gv", "mon"]].copy()
    valid["gv"] = valid["gv"].astype("int64")
    valid = valid.sort_values("mon", kind="mergesort")

    rec = rec.sort_values(["avail", "fyear"], kind="mergesort")
    rec = rec.rename(columns={"GVKEY": "gv", "fyear": "rfy"})
    m = pd.merge_asof(valid, rec[["gv", "avail", "rfy", "debt"]],
                      left_on="mon", right_on="avail", by="gv",
                      direction="backward", allow_exact_matches=True)
    ok = (m["mon"] >= m["avail"]) & (m["mon"] < m["avail"] + 12)
    m["value"] = np.where(ok, m["debt"], np.nan)

    val = np.full(len(link), np.nan)
    val[m["_i"].values] = m["value"].values
    out = pd.DataFrame({"cusip": link["cusip"].values,
                        "date": link["outdate"].values,
                        "value": val.astype("float64")})
    out = out.drop_duplicates(["cusip", "date"], keep="first")
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
