import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(s):
    d = pd.to_datetime(s, errors="coerce")
    return (d.dt.year.astype("float64") * 12 + d.dt.month.astype("float64") - 1)


def load_fx():
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["m"] = midx(fx["datadate"])
    fx["c"] = fx["tocurm"].astype("string").str.strip().str.upper()
    fx = fx.dropna(subset=["m"])
    fx["m"] = fx["m"].astype("int64")
    g = fx.groupby(["m", "c"])["exratm"].first()  # first observed (skips NaN)
    return g.to_dict()


def fx_factor(fxd, m, cur):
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
        k = (int(mv[i]), str(c))
        if k in cache:
            out[i] = cache[k]
            continue
        if k[1] == "USD":
            v = 1.0
        else:
            u = fxd.get((k[0], "USD"), np.nan)
            r = fxd.get((k[0], k[1]), np.nan)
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
    comb["GVKEY"] = comb["GVKEY"].astype("int64")
    comb["dm"] = (comb["dd"].dt.year.astype("int64") * 12 + comb["dd"].dt.month.astype("int64") - 1)
    comb["avail"] = (comb["dm"] + 6).astype("int64")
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
    comb["GVKEY"] = comb["GVKEY"].astype("int64")
    comb["dm"] = (comb["dd"].dt.year.astype("int64") * 12 + comb["dd"].dt.month.astype("int64") - 1)
    ok = (comb["rd"].notna() & (comb["rd"] >= comb["dd"])).to_numpy()
    rm = (comb["rd"].dt.year.astype("float64") * 12 + comb["rd"].dt.month.astype("float64") - 1).to_numpy()
    fallback = (comb["dm"] + 4).to_numpy().astype("float64")
    comb["avail"] = np.where(ok, rm, fallback).astype("int64")
    comb["key"] = ((4 * comb["fyearq"].astype("int64") + comb["fqtr"].astype("int64")) * 100000
                   + comb["dm"]).astype("int64")
    return comb


def dp_calc(dlc, dltt):
    a = np.asarray(dlc, dtype=float)
    b = np.asarray(dltt, dtype=float)
    out = np.where(np.isnan(a), 0.0, a) + 0.5 * np.where(np.isnan(b), 0.0, b)
    both = np.isnan(a) & np.isnan(b)
    out[both] = np.nan
    return out


def main():
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
    link["mi"] = (link["date"].dt.year.astype("int64") * 12 + link["date"].dt.month.astype("int64") - 1)
    eq = pd.read_parquet(IN + "supplied_equity.parquet")
    eq["cusip"] = eq["cusip"].astype("string").str.strip().str.upper()
    eq["mi"] = (eq["date"].dt.year.astype("int64") * 12 + eq["date"].dt.month.astype("int64") - 1)
    eq = eq.drop_duplicates(["cusip", "mi"])
    link = link.drop_duplicates(["cusip", "mi"]).reset_index(drop=True)
    df = link.merge(eq[["cusip", "mi", "mcap", "sd_E", "mu_E"]], on=["cusip", "mi"], how="left")
    yr = (df["mi"] // 12).astype("int64")
    mo = (df["mi"] % 12 + 1).astype("int64")
    df["out_date"] = (pd.to_datetime(pd.DataFrame({"year": yr, "month": mo, "day": 1}))
                      + pd.offsets.MonthEnd(0))

    fxd = load_fx()
    ann = annual_family()
    qtr = quarter_family()
    ann["fx"] = fx_factor(fxd, ann["dm"], ann["curncd"])
    qtr["fx"] = fx_factor(fxd, qtr["dm"], qtr["curncdq"])

    gm = df.loc[df["gvkey"].notna(), ["gvkey", "mi"]].drop_duplicates().copy()
    gm["gvkey"] = gm["gvkey"].astype("int64")
    gm["mi"] = gm["mi"].astype("int64")
    gm = gm.sort_values("mi").reset_index(drop=True)

    # annual
    a = ann.sort_values(["avail", "fyear"], kind="mergesort")[
        ["GVKEY", "avail", "dlc", "dltt", "fx"]].rename(
        columns={"GVKEY": "gvkey", "avail": "a_avail", "dlc": "a_dlc", "dltt": "a_dltt", "fx": "a_fx"})
    a["a_avail"] = a["a_avail"].astype("int64")
    gm = pd.merge_asof(gm, a, left_on="mi", right_on="a_avail", by="gvkey", direction="backward")
    stale = gm["a_avail"].notna() & (gm["mi"] > gm["a_avail"] + 11)
    for c in ["a_dlc", "a_dltt", "a_fx"]:
        gm.loc[stale, c] = np.nan

    # quarterly
    q = qtr.sort_values("avail", kind="mergesort").copy()
    q["cmkey"] = q.groupby("GVKEY")["key"].cummax().astype("int64")
    qa = q[["GVKEY", "avail", "cmkey"]].rename(columns={"GVKEY": "gvkey", "avail": "q_av_sort"})
    qa["q_av_sort"] = qa["q_av_sort"].astype("int64")
    gm = gm.sort_values("mi", kind="mergesort").reset_index(drop=True)
    gm = pd.merge_asof(gm, qa, left_on="mi", right_on="q_av_sort", by="gvkey", direction="backward")
    qs = qtr[["GVKEY", "key", "avail", "dlcq", "dlttq", "fx"]].rename(
        columns={"GVKEY": "gvkey", "key": "cmkey", "avail": "q_avail", "dlcq": "q_dlc",
                 "dlttq": "q_dltt", "fx": "q_fx"})
    gm = gm.merge(qs, on=["gvkey", "cmkey"], how="left")
    qstale = gm["q_avail"].notna() & (gm["mi"] > gm["q_avail"] + 5)
    for c in ["q_dlc", "q_dltt", "q_fx"]:
        gm.loc[qstale, c] = np.nan
    hasq = (gm["q_avail"].notna() & ~qstale).to_numpy()

    qdlc = gm["q_dlc"].copy()
    sub = qdlc.isna() & gm["q_dltt"].notna() & gm["a_dlc"].notna()
    qdlc[sub] = gm.loc[sub, "a_dlc"]
    qdp = dp_calc(qdlc.to_numpy(), gm["q_dltt"].to_numpy()) * gm["q_fx"].to_numpy(float)
    qdp = np.where(hasq, qdp, np.nan)
    adp = dp_calc(gm["a_dlc"].to_numpy(), gm["a_dltt"].to_numpy()) * gm["a_fx"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        use_q = ~np.isnan(qdp) & (qdp > 0)
        dpt = np.where(use_q, qdp, adp)
        dpt = np.where(dpt > 0, dpt, np.nan)
    gm["dp"] = dpt

    df["gvkey"] = df["gvkey"].astype("Int64")
    gm2 = gm[["gvkey", "mi", "dp"]].copy()
    gm2["gvkey"] = gm2["gvkey"].astype("Int64")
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

    res = pd.DataFrame({"cusip": df["cusip"].astype(str),
                        "date": pd.to_datetime(df["out_date"]).astype("datetime64[ns]"),
                        "value": dd.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
