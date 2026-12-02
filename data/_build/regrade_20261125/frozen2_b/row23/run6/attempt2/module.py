import numpy as np
import pandas as pd

IN = "/inputs/"


def mi_from_dt(s):
    s = pd.to_datetime(pd.Series(s).reset_index(drop=True), errors="coerce")
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def combine_annual(main, d1):
    d1g = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1g)].copy()
    main["curncd"] = "USD"
    main["ford"] = np.arange(len(main))
    d1 = d1.copy()
    d1["curncd"] = d1["curncd"].fillna("CAD")
    d1["ford"] = np.arange(len(d1))
    cols = ["GVKEY", "fyear", "datadate", "cogs", "xt", "dlc", "dltt", "curncd", "ford"]
    a = pd.concat([main[cols], d1[cols]], ignore_index=True)
    a = a[a["datadate"].notna()].copy()
    a["prio"] = np.where(a["cogs"].notna(), 0, np.where(a["xt"].notna(), 1, 2))
    a = a.sort_values(["GVKEY", "fyear", "prio", "datadate", "ford"], kind="mergesort")
    g = a.groupby(["GVKEY", "fyear"], sort=False)
    res = g[["dlc", "dltt", "curncd"]].first()
    res["datadate"] = g["datadate"].max()
    res = res.reset_index()
    ym = mi_from_dt(res["datadate"]).values
    res["a_ym"] = ym
    res["a_avail"] = ym + 6
    return res


def combine_quarterly(main, d1):
    d1g = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1g)].copy()
    main["curncdq"] = "USD"
    d1 = d1.copy()
    d1["curncdq"] = d1["curncdq"].fillna("CAD")
    d1["dlcq"] = np.nan
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlcq", "dlttq", "curncdq"]
    q = pd.concat([main[cols], d1[cols]], ignore_index=True)
    q = q[q["datadate"].notna() & q["fyearq"].notna() & q["fqtr"].notna()].copy()
    q["ford"] = np.arange(len(q))
    q["prio"] = np.where(q["cogsq"].notna(), 0, 1)
    q = q.sort_values(["GVKEY", "datadate", "prio", "ford"], kind="mergesort")
    first = q.drop_duplicates(["GVKEY", "datadate"], keep="first")[["GVKEY", "datadate", "fyearq", "fqtr"]]
    g = q.groupby(["GVKEY", "datadate"], sort=False)
    items = g[["rdq", "dlcq", "dlttq", "curncdq"]].first().reset_index()
    res = first.merge(items, on=["GVKEY", "datadate"], how="left").reset_index(drop=True)
    dd = pd.to_datetime(res["datadate"])
    rd = pd.to_datetime(res["rdq"], errors="coerce")
    ok = (rd.notna() & (rd >= dd)).values
    q_ym = mi_from_dt(res["datadate"]).values
    rd_mi = (rd.dt.year * 12 + rd.dt.month - 1).fillna(0).astype("int64").values
    res["q_ym"] = q_ym
    res["u"] = np.where(ok, rd_mi, q_ym + 4).astype("int64")
    days = (dd - pd.Timestamp("1970-01-01")).dt.days.astype("int64").values
    res["key"] = ((4 * res["fyearq"].astype("int64").values + res["fqtr"].astype("int64").values) * 100000
                  + days).astype("int64")
    return res


def main():
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap", "sd_E", "mu_E"])
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    eq["ckey"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["date"] = pd.to_datetime(eq["date"])
    eq["mi"] = mi_from_dt(eq["date"]).values
    lk["ckey"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["date"] = pd.to_datetime(lk["date"])
    lk["mi"] = mi_from_dt(lk["date"]).values
    lk = lk[["ckey", "mi", "gvkey"]].drop_duplicates(["ckey", "mi"])
    lk["gvkey"] = lk["gvkey"].astype("float64")
    df = eq.merge(lk, on=["ckey", "mi"], how="left")
    df = df.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["ym"] = mi_from_dt(fx["datadate"]).values
    fxd = fx.groupby(["ym", "tocurm"])["exratm"].first().to_dict()

    def fx_usd(ym, cur):
        out = np.full(len(ym), np.nan)
        for i, (m, c) in enumerate(zip(ym, cur)):
            if c == "USD":
                out[i] = 1.0
            else:
                u = fxd.get((m, "USD"), np.nan)
                r = fxd.get((m, c), np.nan)
                if np.isfinite(u) and np.isfinite(r) and r != 0:
                    out[i] = u / r
        return out

    ann = combine_annual(
        pd.read_parquet(IN + "ccm_annual.parquet", columns=["GVKEY", "fyear", "datadate", "cogs", "xt", "dlc", "dltt"]),
        pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=["GVKEY", "fyear", "datadate", "curncd", "cogs", "xt", "dlc", "dltt"]))
    qtr = combine_quarterly(
        pd.read_parquet(IN + "ccm_quarterly.parquet", columns=["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlcq", "dlttq"]),
        pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=["GVKEY", "datadate", "fyearq", "fqtr", "curncdq", "rdq", "cogsq", "dlttq"]))

    pairs = df.loc[df["gvkey"].notna(), ["gvkey", "mi"]].drop_duplicates().copy()
    pairs["gvkey"] = pairs["gvkey"].astype("int64")
    pairs["mi"] = pairs["mi"].astype("int64")
    pairs = pairs.sort_values("mi", kind="mergesort").reset_index(drop=True)

    # annual lookup: latest (availability, fyear)
    ar = ann.sort_values(["a_avail", "fyear"], kind="mergesort")[["GVKEY", "a_avail", "a_ym", "dlc", "dltt", "curncd"]]
    ar = ar.rename(columns={"GVKEY": "gvkey", "dlc": "adlc", "dltt": "adltt", "curncd": "acur"})
    ar["gvkey"] = ar["gvkey"].astype("int64")
    ar["a_avail"] = ar["a_avail"].astype("int64")
    pa = pd.merge_asof(pairs, ar, left_on="mi", right_on="a_avail", by="gvkey", direction="backward")
    expired = (pa["a_avail"].notna() & (pa["mi"] >= pa["a_avail"] + 12)).values
    for c in ["adlc", "adltt", "a_ym"]:
        pa.loc[expired, c] = np.nan
    pa.loc[expired, "acur"] = None

    # quarterly lookup: newest fiscal quarter usable
    qr = qtr.rename(columns={"GVKEY": "gvkey"}).copy()
    qr["gvkey"] = qr["gvkey"].astype("int64")
    qinfo = qr.rename(columns={"key": "bestkey", "u": "u_rec"})[
        ["gvkey", "bestkey", "u_rec", "dlcq", "dlttq", "curncdq", "q_ym"]].drop_duplicates(["gvkey", "bestkey"])
    qr = qr.sort_values(["gvkey", "u", "key"], kind="mergesort")
    qr["cmax"] = qr.groupby("gvkey")["key"].cummax()
    qa = qr[["gvkey", "u", "cmax"]].rename(columns={"cmax": "bestkey"}).sort_values("u", kind="mergesort")
    pq = pd.merge_asof(pairs[["gvkey", "mi"]], qa, left_on="mi", right_on="u", by="gvkey", direction="backward")
    pq = pq.merge(qinfo, on=["gvkey", "bestkey"], how="left")
    qnone = (pq["u_rec"].isna() | (pq["mi"] >= pq["u_rec"] + 6)).values
    for c in ["dlcq", "dlttq", "q_ym"]:
        pq.loc[qnone, c] = np.nan
    pq.loc[qnone, "curncdq"] = None

    p = pa.merge(pq[["gvkey", "mi", "dlcq", "dlttq", "curncdq", "q_ym"]], on=["gvkey", "mi"], how="left")

    adlc, adltt = p["adlc"], p["adltt"]
    dpa = np.where(adlc.isna() & adltt.isna(), np.nan, adlc.fillna(0) + 0.5 * adltt.fillna(0))
    afx = np.full(len(p), np.nan)
    m = (p["acur"].notna() & p["a_ym"].notna()).values
    if m.any():
        afx[m] = fx_usd(p.loc[m, "a_ym"].astype("int64").values, p.loc[m, "acur"].values)
    dpa_usd = dpa * afx

    qdlc = p["dlcq"].copy()
    sub = qdlc.isna() & p["dlttq"].notna()
    qdlc[sub] = adlc[sub]
    qdltt = p["dlttq"]
    dpq = np.where(qdlc.isna() & qdltt.isna(), np.nan, qdlc.fillna(0) + 0.5 * qdltt.fillna(0))
    qfx = np.full(len(p), np.nan)
    m = (p["curncdq"].notna() & p["q_ym"].notna()).values
    if m.any():
        qfx[m] = fx_usd(p.loc[m, "q_ym"].astype("int64").values, p.loc[m, "curncdq"].values)
    dpq_usd = dpq * qfx

    with np.errstate(invalid="ignore"):
        dp = np.where(dpq_usd > 0, dpq_usd, dpa_usd)
        dp = np.where(dp > 0, dp, np.nan)
    res = pd.DataFrame({"gvkey": p["gvkey"].astype("float64").values, "mi": p["mi"].values, "dp": dp})

    df = df.merge(res, on=["gvkey", "mi"], how="left")
    E = df["mcap"].values / 1000.0
    E = np.where(E > 0, E, np.nan)
    sd = df["sd_E"].values
    mu = df["mu_E"].values
    D = df["dp"].values
    with np.errstate(all="ignore"):
        sdD = 0.05 + 0.25 * sd
        sA = (E * sd + D * sdD) / (E + D)
        dd = (np.log((E + D) / D) + mu - sA ** 2 / 2) / sA
    dd = np.where(np.isfinite(dd), dd, np.nan)
    out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"], "value": dd.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
