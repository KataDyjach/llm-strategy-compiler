import numpy as np
import pandas as pd

IN = "/inputs/"


def ym_of(s):
    s = pd.to_datetime(s)
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


# ---------------- FX ----------------
def build_fx():
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["ym"] = ym_of(fx["datadate"])
    g = fx.groupby(["ym", "tocurm"])["exratm"].first().unstack()
    if "USD" not in g.columns:
        g["USD"] = np.nan
    fxt = g.rdiv(g["USD"], axis=0)  # USD per unit of c = (USD per GBP)/(c per GBP)
    fxt = fxt.stack(dropna=False).rename("fx").reset_index()
    fxt.columns = ["ym", "cur", "fx"]
    return fxt


def add_fx(df, fxt, curcol, ymcol):
    out = df.merge(fxt, left_on=[ymcol, curcol], right_on=["ym", "cur"], how="left", suffixes=("", "_fx"))
    fxv = out["fx"].to_numpy(dtype=float).copy()
    fxv[(out[curcol] == "USD").to_numpy()] = 1.0
    return fxv


# ---------------- annual ----------------
def load_annual():
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
    m = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    m["cur"] = "USD"
    d["cur"] = d["curncd"].fillna("CAD")
    d = d.drop(columns=["curncd"])
    m = m[~m["GVKEY"].isin(set(d["GVKEY"]))]
    m["fo"] = np.arange(len(m))
    d["fo"] = np.arange(len(d))
    m["fam"] = 0
    d["fam"] = 1
    a = pd.concat([m, d], ignore_index=True)
    a["dd"] = pd.to_datetime(a["datadate"])
    a = a[a["dd"].notna()]
    a["prio"] = np.where(a["cogs"].notna(), 0, np.where(a["xt"].notna(), 1, 2))
    a = a.sort_values(["GVKEY", "fyear", "prio", "dd", "fam", "fo"], kind="mergesort")
    g = a.groupby(["GVKEY", "fyear"], sort=False)
    res = g.agg(dlc_a=("dlc", "first"), dltt_a=("dltt", "first"), cur_a=("cur", "first"),
                dd_a=("dd", "max")).reset_index()
    res["ym_dd"] = (res["dd_a"].dt.year * 12 + res["dd_a"].dt.month - 1).astype("int64")
    res["avail"] = res["ym_dd"] + 6
    return res


# ---------------- quarterly ----------------
def load_quarter():
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlttq"]
    m = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols + ["dlcq"])
    d = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols + ["curncdq"])
    d["dlcq"] = np.nan
    m["cur"] = "USD"
    d["cur"] = d["curncdq"].fillna("CAD")
    d = d.drop(columns=["curncdq"])
    m = m[~m["GVKEY"].isin(set(d["GVKEY"]))]
    m["fam"] = 0
    d["fam"] = 1
    m["fo"] = np.arange(len(m))
    d["fo"] = np.arange(len(d))
    q = pd.concat([m, d], ignore_index=True)
    q["dd"] = pd.to_datetime(q["datadate"], errors="coerce")
    q["rdq_d"] = pd.to_datetime(q["rdq"], errors="coerce")
    q = q[q["dd"].notna() & q["fyearq"].notna() & q["fqtr"].notna()]
    q["prio"] = np.where(q["cogsq"].notna(), 0, 1)
    q = q.sort_values(["GVKEY", "dd", "prio", "fam", "fo"], kind="mergesort")
    g = q.groupby(["GVKEY", "dd"], sort=False)
    res = g.agg(dlcq=("dlcq", "first"), dlttq=("dlttq", "first"), cur_q=("cur", "first"),
                rdq_d=("rdq_d", "first"), fy=("fyearq", "first"), fq=("fqtr", "first")).reset_index()
    res["ym_dd"] = (res["dd"].dt.year * 12 + res["dd"].dt.month - 1).astype("int64")
    ok = res["rdq_d"].notna() & (res["rdq_d"] >= res["dd"])
    rd_ym = (res["rdq_d"].dt.year * 12 + res["rdq_d"].dt.month - 1)
    res["avail"] = np.where(ok, rd_ym, res["ym_dd"] + 4).astype("int64")
    res["key"] = (4 * res["fy"].astype("int64") + res["fq"].astype("int64")) * 100000 + \
        ((res["dd"] - pd.Timestamp("1900-01-01")).dt.days.astype("int64"))
    return res


def main():
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap", "sd_E", "mu_E"])
    link["ym"] = ym_of(link["date"])
    eq["ym"] = ym_of(eq["date"])
    link["ck"] = link["cusip"].astype(str).str.strip().str.upper()
    eq["ck"] = eq["cusip"].astype(str).str.strip().str.upper()
    link = link.drop_duplicates(["ck", "ym"], keep="first")
    eq = eq.drop_duplicates(["ck", "ym"], keep="first")
    df = link.merge(eq[["ck", "ym", "mcap", "sd_E", "mu_E"]], on=["ck", "ym"], how="left")
    df["gv"] = df["gvkey"].astype("float64")

    fxt = build_fx()

    # pairs
    pairs = df.loc[df["gv"].notna(), ["gv", "ym"]].drop_duplicates()
    pairs["gvkey"] = pairs["gv"].astype("int64")
    pairs = pairs[["gvkey", "ym"]].sort_values("ym").reset_index(drop=True)

    # annual
    A = load_annual()
    A["fx_a"] = add_fx(A, fxt, "cur_a", "ym_dd")
    Ar = A[["GVKEY", "fyear", "avail", "dlc_a", "dltt_a", "fx_a"]].rename(columns={"GVKEY": "gvkey"})
    Ar["gvkey"] = Ar["gvkey"].astype("int64")
    Ar["avail"] = Ar["avail"].astype("int64")
    Ar = Ar.sort_values(["avail", "fyear"], kind="mergesort")
    P = pd.merge_asof(pairs, Ar, left_on="ym", right_on="avail", by="gvkey", direction="backward")
    exp = P["ym"] > P["avail"] + 11
    for c in ["dlc_a", "dltt_a", "fx_a"]:
        P.loc[exp, c] = np.nan
    P = P.drop(columns=["avail", "fyear"])

    # quarterly
    Q = load_quarter()
    Q["fx_q"] = add_fx(Q, fxt, "cur_q", "ym_dd")
    Q = Q.rename(columns={"GVKEY": "gvkey"})
    Q["gvkey"] = Q["gvkey"].astype("int64")
    Q = Q.sort_values(["gvkey", "avail", "key"], kind="mergesort")
    Q["bk"] = Q.groupby("gvkey")["key"].cummax()
    R = Q[["gvkey", "avail", "bk"]].sort_values("avail", kind="mergesort")
    P = P.sort_values("ym", kind="mergesort")
    P = pd.merge_asof(P, R, left_on="ym", right_on="avail", by="gvkey", direction="backward")
    P = P.drop(columns=["avail"])
    Qi = Q[["gvkey", "key", "avail", "dlcq", "dlttq", "fx_q"]].rename(columns={"key": "bk", "avail": "q_avail"})
    P = P.merge(Qi, on=["gvkey", "bk"], how="left")
    qexp = P["ym"] > P["q_avail"] + 5
    for c in ["dlcq", "dlttq", "fx_q"]:
        P.loc[qexp, c] = np.nan
    P.loc[qexp, "bk"] = np.nan

    # default points
    dlcq = P["dlcq"].to_numpy(dtype=float).copy()
    dltq = P["dlttq"].to_numpy(dtype=float)
    dlc_a = P["dlc_a"].to_numpy(dtype=float)
    dltt_a = P["dltt_a"].to_numpy(dtype=float)
    sub = np.isnan(dlcq) & ~np.isnan(dltq)
    dlcq = np.where(sub, dlc_a, dlcq)
    qhas = ~(np.isnan(dlcq) & np.isnan(dltq))
    dpq = np.where(qhas, np.nan_to_num(dlcq) + 0.5 * np.nan_to_num(dltq), np.nan)
    dpq = dpq * P["fx_q"].to_numpy(dtype=float)
    ahas = ~(np.isnan(dlc_a) & np.isnan(dltt_a))
    dpa = np.where(ahas, np.nan_to_num(dlc_a) + 0.5 * np.nan_to_num(dltt_a), np.nan)
    dpa = dpa * P["fx_a"].to_numpy(dtype=float)
    use_q = ~np.isnan(dpq) & (dpq > 0)
    dp = np.where(use_q, dpq, dpa)
    dp = np.where(dp > 0, dp, np.nan)
    P["dp"] = dp
    P = P[["gvkey", "ym", "dp"]]

    df["gvkey_i"] = df["gv"]
    df = df.merge(P.assign(gv=P["gvkey"].astype("float64")).drop(columns=["gvkey"]),
                  on=["gv", "ym"], how="left")

    E = df["mcap"].to_numpy(dtype=float) / 1000.0
    E = np.where(E > 0, E, np.nan)
    sd = df["sd_E"].to_numpy(dtype=float)
    mu = df["mu_E"].to_numpy(dtype=float)
    D = df["dp"].to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        sdD = 0.05 + 0.25 * sd
        sa = (E * sd + D * sdD) / (E + D)
        dd = (np.log((E + D) / D) + mu - sa ** 2 / 2) / sa
    dd = np.where(np.isfinite(dd) & (sa > 0), dd, np.nan)

    dates = pd.PeriodIndex.from_ordinals(df["ym"].to_numpy() - 1970 * 12, freq="M").to_timestamp(how="end").normalize()
    out = pd.DataFrame({
        "cusip": df["cusip"].astype(str).to_numpy(),
        "date": pd.DatetimeIndex(dates).astype("datetime64[ns]"),
        "value": dd.astype("float64"),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
