import numpy as np
import pandas as pd

IN = "/inputs/"


def month_idx(s):
    return s.dt.year * 12 + (s.dt.month - 1)


def load_annual(fname, has_cur):
    cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"] + (["curncd"] if has_cur else [])
    df = pd.read_parquet(IN + fname, columns=cols)
    df["datadate"] = pd.to_datetime(df["datadate"])
    rank = {"P": 0, "C": 1, "J": 2, "N": 3}
    df["lr"] = df["LINKPRIM"].map(rank).fillna(4)
    df["nn"] = df["dlc"].notna().astype(int) + df["dltt"].notna().astype(int)
    df = df.sort_values(["GVKEY", "datadate", "nn", "lr"], ascending=[True, True, False, True])
    # first non-null per column within gvkey-datadate (rows sorted by completeness, link rank)
    agg = {"dlc": "first", "dltt": "first"}
    if has_cur:
        agg["curncd"] = "first"
    g = df.groupby(["GVKEY", "datadate"], as_index=False).agg(agg)
    return g


def main():
    main_a = load_annual("ccm_annual.parquet", False)
    main_a["prio"] = 0
    main_a["fx"] = 1.0

    d1 = load_annual("ccm_annual_d1.parquet", True)
    d1["prio"] = 1
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["datadate"] = pd.to_datetime(fx["datadate"])
    fx = fx.dropna(subset=["exratm"])
    usd = fx[fx["tocurm"] == "USD"][["datadate", "exratm"]].rename(columns={"exratm": "usd"})
    cad = fx[fx["tocurm"] == "CAD"][["datadate", "exratm"]].rename(columns={"exratm": "cad"})
    usd = usd.drop_duplicates("datadate").sort_values("datadate")
    cad = cad.drop_duplicates("datadate").sort_values("datadate")
    rate = pd.merge(usd, cad, on="datadate", how="inner")
    rate["fx"] = rate["usd"] / rate["cad"]
    rate = rate[["datadate", "fx"]].sort_values("datadate")
    d1 = d1.sort_values("datadate")
    d1 = pd.merge_asof(d1, rate, on="datadate", direction="backward")
    # rows with non-CAD currency (if any) can't be converted
    d1.loc[d1["curncd"].notna() & (d1["curncd"] != "CAD"), "fx"] = np.nan
    d1 = d1.drop(columns=["curncd"])

    a = pd.concat([main_a, d1], ignore_index=True)
    both = a[["dlc", "dltt"]]
    debt = both.fillna(0).sum(axis=1)
    debt[both.isna().all(axis=1)] = np.nan
    a["debt"] = debt * a["fx"]
    a = a.sort_values(["GVKEY", "datadate", "prio"]).drop_duplicates(["GVKEY", "datadate"], keep="first")
    a["m0"] = month_idx(a["datadate"])

    # expand: usable months m0+6 .. m0+17
    parts = []
    for k in range(6, 18):
        t = a[["GVKEY", "datadate", "debt"]].copy()
        t["mi"] = a["m0"] + k
        parts.append(t)
    e = pd.concat(parts, ignore_index=True)
    e = e.sort_values(["GVKEY", "mi", "datadate"]).drop_duplicates(["GVKEY", "mi"], keep="last")
    e = e[["GVKEY", "mi", "debt"]].rename(columns={"GVKEY": "gvkey"})
    e["gvkey"] = e["gvkey"].astype("int64")

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"])
    link["mi"] = month_idx(link["date"])
    link["gk"] = link["gvkey"].astype("Int64")
    link["gk_i"] = link["gk"].fillna(-1).astype("int64")
    e = e.rename(columns={"gvkey": "gk_i"})
    m = link.merge(e, on=["gk_i", "mi"], how="left")
    m.loc[m["gk"].isna(), "debt"] = np.nan
    m["date"] = (m["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    out = m[["cusip", "date", "debt"]].rename(columns={"debt": "value"})
    out["value"] = out["value"].astype("float64")
    out = out.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
