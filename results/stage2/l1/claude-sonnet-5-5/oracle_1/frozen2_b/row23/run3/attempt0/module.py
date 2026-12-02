import numpy as np
import pandas as pd

IN = "/inputs/"


def mi_from_dt(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def read(name, cols):
    return pd.read_parquet(IN + name, columns=cols)


# ---------------- FX ----------------
def build_fx():
    fx = read("fx_monthly.parquet", ["datadate", "tocurm", "exratm", "fromcurm"])
    fx = fx[fx["fromcurm"] == "GBP"].dropna(subset=["exratm"])
    fx["m"] = mi_from_dt(pd.to_datetime(fx["datadate"]))
    fx = fx.reset_index(drop=True)
    g = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().reset_index()
    usd = g[g["tocurm"] == "USD"].set_index("m")["exratm"]
    g = g[g["tocurm"] != "USD"].copy()
    g["usd"] = g["m"].map(usd)
    g["fx"] = g["usd"] / g["exratm"]
    g = g.dropna(subset=["fx"])
    return g.rename(columns={"tocurm": "cur"})[["m", "cur", "fx"]]


def add_fx(df, fxt, curcol, mcol, out):
    df = df.merge(fxt, how="left", left_on=[curcol, mcol], right_on=["cur", "m"], suffixes=("", "_fx"))
    df[out] = np.where(df[curcol] == "USD", 1.0, df["fx"])
    return df.drop(columns=[c for c in ["cur", "m_fx", "fx"] if c in df.columns])


def combine_first(df, keys, items, order_cols):
    df = df.sort_values(order_cols, kind="mergesort")
    return df.groupby(keys, sort=False)[items].first().reset_index()


# ---------------- Annual ----------------
def build_annual(fxt):
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
    main = read("ccm_annual.parquet", cols)
    d1 = read("ccm_annual_d1.parquet", cols + ["curncd"])
    d1["curncd"] = d1["curncd"].fillna("CAD")
    main = main[~main["GVKEY"].isin(set(d1["GVKEY"]))].copy()
    main["curncd"] = "USD"
    a = pd.concat([main, d1], ignore_index=True)
    a = a.dropna(subset=["datadate", "fyear"])
    a["ford"] = np.arange(len(a))
    a["dd"] = pd.to_datetime(a["datadate"])
    a["prio"] = np.where(a["cogs"].notna(), 0, np.where(a["xt"].notna(), 1, 2))
    a = a.sort_values(["GVKEY", "fyear", "prio", "dd", "ford"], kind="mergesort")
    g = a.groupby(["GVKEY", "fyear"], sort=False)
    res = g[["dlc", "dltt", "curncd"]].first()
    res["dd"] = g["dd"].max()
    res = res.reset_index()
    res["m_end"] = mi_from_dt(res["dd"])
    res["avail"] = res["m_end"] + 6
    res = add_fx(res, fxt, "curncd", "m_end", "fx_a")
    res["key"] = res["avail"] * 10000 + res["fyear"].astype("int64")
    return res[["GVKEY", "key", "avail", "dlc", "dltt", "fx_a"]].rename(
        columns={"dlc": "a_dlc", "dltt": "a_dltt"})


# ---------------- Quarterly ----------------
def build_quarterly(fxt):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlcq", "dlttq"]
    main = read("ccm_quarterly.parquet", cols)
    d1 = read("ccm_quarterly_d1.parquet", [c for c in cols if c != "dlcq"] + ["curncdq"])
    d1["dlcq"] = np.nan
    d1["curncdq"] = d1["curncdq"].fillna("CAD")
    main = main[~main["GVKEY"].isin(set(d1["GVKEY"]))].copy()
    main["curncdq"] = "USD"
    q = pd.concat([main, d1], ignore_index=True)
    q = q.dropna(subset=["datadate", "fyearq", "fqtr"])
    q["ford"] = np.arange(len(q))
    q["prio"] = np.where(q["cogsq"].notna(), 0, 1)
    q = q.sort_values(["GVKEY", "datadate", "prio", "ford"], kind="mergesort")
    g = q.groupby(["GVKEY", "datadate"], sort=False)
    res = g[["dlcq", "dlttq", "rdq", "curncdq", "fyearq", "fqtr"]].first().reset_index()
    res["dd"] = pd.to_datetime(res["datadate"])
    res["rd"] = pd.to_datetime(res["rdq"], errors="coerce")
    use_rd = res["rd"].notna() & (res["rd"] >= res["dd"])
    m_end = mi_from_dt(res["dd"])
    res["m_end"] = m_end
    res["avail"] = np.where(use_rd, mi_from_dt(res["rd"].fillna(res["dd"])), m_end + 4)
    res["avail"] = res["avail"].astype("int64")
    res["comp"] = (4 * res["fyearq"].astype("int64") + res["fqtr"].astype("int64")) * 1_000_000 \
        + (res["dd"].map(pd.Timestamp.toordinal)).astype("int64")
    res = add_fx(res, fxt, "curncdq", "m_end", "fx_q")
    return res[["GVKEY", "avail", "comp", "dlcq", "dlttq", "fx_q"]]


def main():
    fxt = build_fx()
    ann = build_annual(fxt)
    qtr = build_quarterly(fxt)

    link = read("link.parquet", ["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["m"] = mi_from_dt(pd.to_datetime(link["date"]))
    link = link.dropna(subset=["gvkey"])
    link["gvkey"] = link["gvkey"].astype("int64")
    link = link.drop_duplicates(["cusip", "m"])[["cusip", "m", "gvkey"]]

    eq = read("supplied_equity.parquet", ["cusip", "date", "mcap", "sd_E", "mu_E"])
    eq["cusip_raw"] = eq["cusip"].astype(str)
    eq["cusip"] = eq["cusip_raw"].str.strip().str.upper()
    eq["date"] = pd.to_datetime(eq["date"]).dt.normalize() + pd.offsets.MonthEnd(0)
    eq["m"] = mi_from_dt(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"]).reset_index(drop=True)
    eq = eq.merge(link, how="left", on=["cusip", "m"])

    # unique gvkey-month grid
    gm = eq.loc[eq["gvkey"].notna(), ["gvkey", "m"]].drop_duplicates()
    gm["gvkey"] = gm["gvkey"].astype("int64")

    # annual asof
    gm["qkey"] = gm["m"] * 10000 + 9999
    gm = gm.sort_values("qkey").reset_index(drop=True)
    ann_s = ann.sort_values("key").reset_index(drop=True)
    gm = pd.merge_asof(gm, ann_s, left_on="qkey", right_on="key", left_by="gvkey", right_by="GVKEY")
    ok = gm["avail"].notna() & (gm["m"] <= gm["avail"] + 11)
    for c in ["a_dlc", "a_dltt", "fx_a"]:
        gm.loc[~ok, c] = np.nan
    gm = gm[["gvkey", "m", "a_dlc", "a_dltt", "fx_a"]]

    # quarterly: best composite among those available
    ev = qtr.groupby(["GVKEY", "avail"], as_index=False)["comp"].max().sort_values(["GVKEY", "avail"])
    ev["cmax"] = ev.groupby("GVKEY")["comp"].cummax()
    ev = ev.sort_values("avail").reset_index(drop=True)
    gm = gm.sort_values("m").reset_index(drop=True)
    gm = pd.merge_asof(gm, ev[["GVKEY", "avail", "cmax"]], left_on="m", right_on="avail",
                       left_by="gvkey", right_by="GVKEY")
    gm = gm.drop(columns=["GVKEY", "avail"])
    gm = gm.rename(columns={"cmax": "comp"})
    qsel = qtr.rename(columns={"GVKEY": "gvkey", "avail": "q_avail"})
    gm = gm.merge(qsel, how="left", on=["gvkey", "comp"])
    okq = gm["comp"].notna() & (gm["m"] <= gm["q_avail"] + 5)
    for c in ["dlcq", "dlttq", "fx_q"]:
        gm.loc[~okq, c] = np.nan

    # default point
    dlcq = gm["dlcq"].copy()
    sub = dlcq.isna() & gm["dlttq"].notna()
    dlcq[sub] = gm.loc[sub, "a_dlc"]
    qs = dlcq.fillna(0.0) * 1.0 + 0.5 * gm["dlttq"].fillna(0.0)
    qs = qs.where(dlcq.notna() | gm["dlttq"].notna())
    dp_q = qs * gm["fx_q"]
    as_ = gm["a_dlc"].fillna(0.0) + 0.5 * gm["a_dltt"].fillna(0.0)
    as_ = as_.where(gm["a_dlc"].notna() | gm["a_dltt"].notna())
    dp_a = as_ * gm["fx_a"]
    dp = dp_q.where(dp_q.notna() & (dp_q > 0), dp_a)
    dp = dp.where(dp > 0)
    gm["dp"] = dp
    gm = gm[["gvkey", "m", "dp"]]

    eq = eq.merge(gm, how="left", left_on=["gvkey", "m"], right_on=["gvkey", "m"])
    E = eq["mcap"] / 1000.0
    E = E.where(E > 0)
    sd = eq["sd_E"]
    mu = eq["mu_E"]
    D = eq["dp"]
    sdD = 0.05 + 0.25 * sd
    sa = (E * sd + D * sdD) / (E + D)
    sa = sa.where(sa > 0)
    dd = (np.log((E + D) / D) + mu - sa ** 2 / 2.0) / sa
    dd = dd.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame({
        "cusip": eq["cusip_raw"].astype(str),
        "date": pd.to_datetime(eq["date"]).astype("datetime64[ns]"),
        "value": dd.astype("float64").values,
    })
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
