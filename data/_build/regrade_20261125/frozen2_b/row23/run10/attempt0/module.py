import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(s):
    d = pd.to_datetime(s, errors="coerce")
    return (d.dt.year * 12 + d.dt.month - 1)


def load_fx():
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["m"] = midx(fx["datadate"])
    fx["c"] = fx["tocurm"].astype("string").str.strip().str.upper()
    fx = fx.dropna(subset=["m"])
    g = fx.groupby(["m", "c"])["exratm"].first()  # first observed (skips NaN)
    return g.to_dict()


def fx_factor(fxd, m, cur):
    # m: Series of month idx (float/int, may be NaN), cur: Series currency strings
    out = np.full(len(m), np.nan)
    mv = m.to_numpy()
    cv = cur.astype("string").str.strip().str.upper().to_numpy()
    cache = {}
    for i in range(len(mv)):
        if pd.isna(mv[i]):
            continue
        c = cv[i]
        if c is pd.NA or c is None or (isinstance(c, float) and np.isnan(c)):
            continue
        k = (int(mv[i]), c)
        if k in cache:
            out[i] = cache[k]
            continue
        if c == "USD":
            v = 1.0
        else:
            u = fxd.get((k[0], "USD"), np.nan)
            r = fxd.get((k[0], c), np.nan)
            v = u / r if (pd.notna(u) and pd.notna(r) and r != 0) else np.nan
        cache[k] = v
        out[i] = v
    return out


def annual_family():
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
    main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    main = main[~main["GVKEY"].isin(set(d1["GVKEY"]))].copy()
    main["curncd"] = "USD"
    df = pd.concat([main, d1], ignore_index=True)
    df["order"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"], errors="coerce")
    df = df.dropna(subset=["dd"])
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "dd", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[["dlc", "dltt", "curncd"]].first()
    comb["dd"] = g["dd"].max()
    comb = comb.reset_index()
    comb["dm"] = comb["dd"].dt.year * 12 + comb["dd"].dt.month - 1
    comb["avail"] = comb["dm"] + 6
    return comb


def quarter_family():
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlttq"]
    main = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols + ["dlcq"])
    d1 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols + ["curncdq"])
    d1["dlcq"] = np.nan
    main = main[~main["GVKEY"].isin(set(d1["GVKEY"]))].copy()
    main["curncdq"] = "USD"
    df = pd.concat([main, d1], ignore_index=True)
    df["order"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"], errors="coerce")
    df = df.dropna(subset=["dd", "fyearq", "fqtr"])
    df["rd"] = pd.to_datetime(df["rdq"], errors="coerce")
    df["prio"] = np.where(df["cogsq"].notna(), 0, 1)
    df = df.sort_values(["GVKEY", "dd", "prio", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "dd"], sort=False)
    comb = g[["fyearq", "fqtr", "dlcq", "dlttq", "curncdq", "rd"]].first().reset_index()
    comb["dm"] = comb["dd"].dt.year * 12 + comb["dd"].dt.month - 1
    ok = comb["rd"].notna() & (comb["rd"] >= comb["dd"])
    rm = comb["rd"].dt.year * 12 + comb["rd"].dt.month - 1
    comb["avail"] = np.where(ok, rm, comb["dm"] + 4).astype("int64")
    comb["key"] = (4 * comb["fyearq"].astype("int64") + comb["fqtr"].astype("int64")) * 100000 + comb["dm"]
    return comb


def dp_calc(dlc, dltt):
    a = dlc.to_numpy(float)
    b = dltt.to_numpy(float)
    out = np.where(np.isnan(a), 0.0, a) + 0.5 * np.where(np.isnan(b), 0.0, b)
    both = np.isnan(a) & np.isnan(b)
    out[both] = np.nan
    return out


def main():
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
    link["mi"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype("int64")
    eq = pd.read_parquet(IN + "supplied_equity.parquet")
    eq["cusip"] = eq["cusip"].astype("string").str.strip().str.upper()
    eq["mi"] = (eq["date"].dt.year * 12 + eq["date"].dt.month - 1).astype("int64")
    eq = eq.drop_duplicates(["cusip", "mi"])
    link = link.drop_duplicates(["cusip", "mi"]).reset_index(drop=True)
    df = link.merge(eq[["cusip", "mi", "mcap", "sd_E", "mu_E"]], on=["cusip", "mi"], how="left")
    df["out_date"] = (pd.to_datetime(dict(year=(df["mi"] // 12), month=(df["mi"] % 12 + 1), day=1))
                      + pd.offsets.MonthEnd(0))

    fxd = load_fx()
    ann = annual_family()
    qtr = quarter_family()
    ann["fx"] = fx_factor(fxd, ann["dm"], ann["curncd"])
    qtr["fx"] = fx_factor(fxd, qtr["dm"], qtr["curncdq"])

    # unique issuer-months
    gm = df.loc[df["gvkey"].notna(), ["gvkey", "mi"]].drop_duplicates().copy()
    gm["gvkey"] = gm["gvkey"].astype("int64")
    gm = gm.sort_values("mi").reset_index(drop=True)

    # annual
    a = ann.sort_values(["avail", "fyear"], kind="mergesort")[
        ["GVKEY", "avail", "fyear", "dlc", "dltt", "fx"]].rename(columns={"GVKEY": "gvkey"})
    a = a.sort_values("avail", kind="mergesort")
    gm = pd.merge_asof(gm, a.rename(columns={"avail": "a_avail", "dlc": "a_dlc", "dltt": "a_dltt", "fx": "a_fx"}),
                       left_on="mi", right_on="a_avail", by="gvkey", direction="backward")
    stale = gm["a_avail"].notna() & (gm["mi"] > gm["a_avail"] + 11)
    for c in ["a_dlc", "a_dltt", "a_fx"]:
        gm.loc[stale, c] = np.nan

    # quarterly
    q = qtr.sort_values("avail", kind="mergesort").copy()
    q["cmkey"] = q.groupby("GVKEY")["key"].cummax()
    qa = q[["GVKEY", "avail", "cmkey"]].rename(columns={"GVKEY": "gvkey", "avail": "q_av_sort"})
    gm = pd.merge_asof(gm.sort_values("mi"), qa.sort_values("q_av_sort"),
                       left_on="mi", right_on="q_av_sort", by="gvkey", direction="backward")
    qs = qtr[["GVKEY", "key", "avail", "dlcq", "dlttq", "fx"]].rename(
        columns={"GVKEY": "gvkey", "key": "cmkey", "avail": "q_avail", "dlcq": "q_dlc", "dlttq": "q_dltt", "fx": "q_fx"})
    gm = gm.merge(qs, on=["gvkey", "cmkey"], how="left")
    qstale = gm["q_avail"].notna() & (gm["mi"] > gm["q_avail"] + 5)
    for c in ["q_dlc", "q_dltt", "q_fx"]:
        gm.loc[qstale, c] = np.nan
    hasq = gm["q_avail"].notna() & ~qstale

    # quarterly default point
    qdlc = gm["q_dlc"].copy()
    sub = qdlc.isna() & gm["q_dltt"].notna() & gm["a_dlc"].notna()
    qdlc[sub] = gm.loc[sub, "a_dlc"]
    qdp = dp_calc(qdlc, gm["q_dltt"]) * gm["q_fx"].to_numpy()
    qdp = np.where(hasq.to_numpy(), qdp, np.nan)
    adp = dp_calc(gm["a_dlc"], gm["a_dltt"]) * gm["a_fx"].to_numpy()
    use_q = ~np.isnan(qdp) & (qdp > 0)
    dpt = np.where(use_q, qdp, adp)
    dpt = np.where(dpt > 0, dpt, np.nan)
    gm["dp"] = dpt

    df["gvkey"] = df["gvkey"].astype("Int64")
    gm2 = gm[["gvkey", "mi", "dp"]]
    df = df.merge(gm2, on=["gvkey", "mi"], how="left")

    E = df["mcap"].to_numpy(float) / 1000.0
    sd = df["sd_E"].to_numpy(float)
    mu = df["mu_E"].to_numpy(float)
    D = df["dp"].to_numpy(float)
    E = np.where(E > 0, E, np.nan)
    with np.errstate(all="ignore"):
        sdD = 0.05 + 0.25 * sd
        sa = (E * sd + D * sdD) / (E + D)
        dd = (np.log((E + D) / D) + mu - sa ** 2 / 2) / sa
    dd = np.where(np.isfinite(dd) & (sa > 0), dd, np.nan)

    res = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["out_date"].astype("datetime64[ns]"),
                        "value": dd.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
