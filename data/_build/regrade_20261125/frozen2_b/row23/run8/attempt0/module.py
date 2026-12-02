import numpy as np
import pandas as pd

IN = "/inputs/"


def mon_int(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def norm_cusip(s):
    return s.astype(str).str.strip().str.upper()


# ---------------- FX ----------------
def build_fx():
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["mon"] = mon_int(pd.to_datetime(fx["datadate"]))
    fx["tocurm"] = fx["tocurm"].astype(str).str.strip().str.upper()
    g = fx.groupby(["mon", "tocurm"], sort=False)["exratm"].first().reset_index()
    usd = g[g.tocurm == "USD"].set_index("mon")["exratm"]
    g = g[g.tocurm != "USD"].copy()
    g["usd"] = g["mon"].map(usd)
    g["rate"] = g["usd"] / g["exratm"]
    g.loc[~(g["exratm"] > 0), "rate"] = np.nan
    g = g.rename(columns={"tocurm": "cur"})[["mon", "cur", "rate"]]
    return g


FXT = build_fx()


def fx_lookup(cur, mon):
    d = pd.DataFrame({"cur": cur.astype(str).str.strip().str.upper().values, "mon": mon.values})
    d = d.merge(FXT, on=["mon", "cur"], how="left")
    r = d["rate"].values.copy()
    r[(d["cur"] == "USD").values] = 1.0
    return r


# ---------------- Annual ----------------
def build_annual():
    cols = ["GVKEY", "fyear", "datadate", "cogs", "xt", "dlc", "dltt"]
    m = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    m["curncd"] = "USD"
    d["curncd"] = d["curncd"].astype(object).where(d["curncd"].notna(), None)
    d1keys = set(d["GVKEY"].unique())
    m = m[~m["GVKEY"].isin(d1keys)]
    outs = []
    for df in (m, d):
        df = df.copy()
        df["order"] = np.arange(len(df))
        df["dd"] = pd.to_datetime(df["datadate"])
        df = df[df["dd"].notna()]
        df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
        df = df.sort_values(["GVKEY", "fyear", "prio", "dd", "order"], kind="mergesort")
        g = df.groupby(["GVKEY", "fyear"], sort=False)
        res = g[["dlc", "dltt", "curncd"]].first()
        res["dd"] = g["dd"].max()
        outs.append(res.reset_index())
    a = pd.concat(outs, ignore_index=True)
    a["curncd"] = a["curncd"].fillna("CAD")
    a.loc[a["GVKEY"].isin(set(m["GVKEY"])) & ~a["GVKEY"].isin(d1keys), "curncd"] = "USD"
    a["ddmon"] = mon_int(a["dd"])
    a["avail"] = a["ddmon"] + 6
    a["fx"] = fx_lookup(a["curncd"], a["ddmon"])
    a = a.rename(columns={"GVKEY": "gvkey"})
    a["gvkey"] = a["gvkey"].astype("int64")
    a = a.sort_values(["avail", "fyear"], kind="mergesort").reset_index(drop=True)
    return a[["gvkey", "avail", "fyear", "dlc", "dltt", "fx"]]


# ---------------- Quarterly ----------------
def build_quarterly():
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlttq"]
    m = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols + ["dlcq"])
    d = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols + ["curncdq"])
    d["dlcq"] = np.nan
    m["curncdq"] = "USD"
    d1keys = set(d["GVKEY"].unique())
    m = m[~m["GVKEY"].isin(d1keys)]
    outs = []
    for df in (m, d):
        df = df.copy()
        df["order"] = np.arange(len(df))
        df["dd"] = pd.to_datetime(df["datadate"], errors="coerce")
        df["rd"] = pd.to_datetime(df["rdq"], errors="coerce")
        df = df[df["dd"].notna() & df["fyearq"].notna() & df["fqtr"].notna()]
        df["prio"] = np.where(df["cogsq"].notna(), 0, 1)
        df["curncdq"] = df["curncdq"].astype(object).where(df["curncdq"].notna(), None)
        df = df.sort_values(["GVKEY", "dd", "prio", "order"], kind="mergesort")
        g = df.groupby(["GVKEY", "dd"], sort=False)
        res = g[["dlcq", "dlttq", "rd", "curncdq"]].first()
        res["fyearq"] = g["fyearq"].first()
        res["fqtr"] = g["fqtr"].first()
        outs.append(res.reset_index())
    q = pd.concat(outs, ignore_index=True)
    is_d1 = q["GVKEY"].isin(d1keys)
    q["curncdq"] = np.where(is_d1, q["curncdq"].fillna("CAD"), "USD")
    q["ddmon"] = mon_int(q["dd"])
    # availability
    rd_ok = q["rd"].notna() & (q["rd"] >= q["dd"])
    rdmon = mon_int(q["rd"].fillna(q["dd"]))
    q["avail"] = np.where(rd_ok, rdmon, q["ddmon"] + 4)
    q["fx"] = fx_lookup(q["curncdq"], q["ddmon"])
    q["comp"] = (4 * q["fyearq"].astype("int64") + q["fqtr"].astype("int64")) * 10_000_000 + (
        q["dd"].values.astype("datetime64[D]").astype("int64") + 1_000_000)
    q = q.rename(columns={"GVKEY": "gvkey"})
    q["gvkey"] = q["gvkey"].astype("int64")
    q = q.sort_values(["gvkey", "avail", "comp"], kind="mergesort").reset_index(drop=True)
    q["cumcomp"] = q.groupby("gvkey", sort=False)["comp"].cummax()
    return q


def main():
    eq = pd.read_parquet(IN + "supplied_equity.parquet")
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    eq["key"] = norm_cusip(eq["cusip"])
    eq["mon"] = mon_int(pd.to_datetime(eq["date"]))
    lk["key"] = norm_cusip(lk["cusip"])
    lk["mon"] = mon_int(pd.to_datetime(lk["date"]))
    lk = lk.drop_duplicates(["key", "mon"])[["key", "mon", "gvkey"]]
    eq = eq.drop_duplicates(["key", "mon"]).reset_index(drop=True)
    eq = eq.merge(lk, on=["key", "mon"], how="left")

    out = pd.DataFrame({"cusip": eq["cusip"].astype(str),
                        "date": pd.to_datetime(eq["date"]).astype("datetime64[ns]"),
                        "value": np.nan})

    E = eq["mcap"].values / 1000.0
    sE = eq["sd_E"].values
    mu = eq["mu_E"].values
    ok = eq["gvkey"].notna().values & np.isfinite(E) & (E > 0) & np.isfinite(sE) & np.isfinite(mu)
    work = pd.DataFrame({"idx": np.arange(len(eq))[ok],
                         "gvkey": eq["gvkey"][ok].astype("int64").values,
                         "mon": eq["mon"][ok].values})
    work = work.sort_values("mon", kind="mergesort").reset_index(drop=True)

    # annual
    a = build_annual()
    a_sorted = a.sort_values("avail", kind="mergesort").reset_index(drop=True)
    w = pd.merge_asof(work, a_sorted.rename(columns={"avail": "a_avail", "fyear": "a_fy",
                                                     "dlc": "a_dlc", "dltt": "a_dltt", "fx": "a_fx"}),
                      left_on="mon", right_on="a_avail", by="gvkey", direction="backward")
    expired = w["a_avail"].isna() | (w["mon"] >= w["a_avail"] + 12)
    for c in ["a_dlc", "a_dltt", "a_fx"]:
        w.loc[expired, c] = np.nan

    # quarterly
    q = build_quarterly()
    qr = q[["gvkey", "avail", "cumcomp"]].sort_values("avail", kind="mergesort")
    w = w.sort_values("mon", kind="mergesort")
    w = pd.merge_asof(w, qr.rename(columns={"avail": "q_avail_last"}), left_on="mon",
                      right_on="q_avail_last", by="gvkey", direction="backward")
    qd = q[["gvkey", "comp", "avail", "dlcq", "dlttq", "fx"]].rename(
        columns={"comp": "cumcomp", "avail": "q_avail", "fx": "q_fx"})
    w = w.merge(qd, on=["gvkey", "cumcomp"], how="left")
    qexp = w["q_avail"].isna() | (w["mon"] > w["q_avail"] + 5)
    for c in ["dlcq", "dlttq", "q_fx"]:
        w.loc[qexp, c] = np.nan

    def dpoint(c, l):
        both_na = c.isna() & l.isna()
        v = c.fillna(0) + 0.5 * l.fillna(0)
        return v.where(~both_na)

    c = w["dlcq"].copy()
    sub = c.isna() & w["dlttq"].notna()
    c = c.where(~sub, w["a_dlc"])
    dpq = dpoint(c, w["dlttq"]) * w["q_fx"]
    dpa = dpoint(w["a_dlc"], w["a_dltt"]) * w["a_fx"]
    use_a = dpq.isna() | ~(dpq > 0)
    dp = dpq.where(~use_a, dpa)
    dp = dp.where(dp > 0)

    idx = w["idx"].values
    Ev = E[idx]
    sEv = sE[idx]
    muv = mu[idx]
    D = dp.values
    sD = 0.05 + 0.25 * sEv
    sA = (Ev * sEv + D * sD) / (Ev + D)
    dd = (np.log((Ev + D) / D) + muv - sA ** 2 / 2) / sA
    dd = np.where(np.isfinite(dd), dd, np.nan)
    vals = np.full(len(eq), np.nan)
    vals[idx] = dd
    out["value"] = vals.astype("float64")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
