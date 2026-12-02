import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


def pick_latest(rec, panel, valid_months):
    """rec: gvkey, dd (int datadate ordinal), u (usable month idx), plus payload.
    panel: gvkey, t (month idx). Returns panel with payload of newest usable
    record (newest by datadate among those usable by t), NaN payload if expired."""
    rec = rec.sort_values(["gvkey", "u", "dd"]).copy()
    rec["cm"] = rec.groupby("gvkey")["dd"].cummax()
    asof = rec[["gvkey", "u", "cm"]].drop_duplicates(["gvkey", "u"], keep="last")
    asof = asof.sort_values("u")
    p = panel.sort_values("t")
    m = pd.merge_asof(p, asof, left_on="t", right_on="u", by="gvkey",
                      direction="backward")
    m = m.drop(columns=["u"])
    pay = rec.drop(columns=["cm"]).rename(columns={"dd": "cm"})
    m = m.merge(pay, on=["gvkey", "cm"], how="left")
    ok = (m["t"] - m["u"]) <= (valid_months - 1)
    m.loc[~ok, "debt"] = np.nan
    return m[["gvkey", "t", "debt"]]


def dedupe(df, keys, prio_col=None):
    if prio_col is not None:
        order = {"P": 0, "C": 1, "J": 2, "N": 3}
        df = df.assign(_p=df[prio_col].map(order).fillna(9)).sort_values(keys + ["_p"])
        df = df.drop(columns=["_p", prio_col])
    else:
        df = df.sort_values(keys)
    return df.groupby(keys, as_index=False).first()


def main():
    # ---------- FX ----------
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
    fx = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
    fx["usd_per_cad"] = fx["USD"] / fx["CAD"]
    fx = fx[["usd_per_cad"]].dropna().reset_index()
    fx["fxd"] = pd.to_datetime(fx["datadate"])
    fx = fx.sort_values("fxd")[["fxd", "usd_per_cad"]]

    def to_usd_k(df, debt_col):
        """df has datadate (str), debt in millions of reporting ccy, cad flag."""
        d = df.copy()
        d["fxd"] = pd.to_datetime(d["datadate"])
        d = d.sort_values("fxd")
        d = pd.merge_asof(d, fx, on="fxd", direction="backward")
        rate = np.where(d["cad"], d["usd_per_cad"], 1.0)
        d["debt"] = d[debt_col] * rate * 1000.0
        return d

    # ---------- annual ----------
    a = pd.read_parquet(IN + "ccm_annual.parquet",
                        columns=["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"])
    a["cad"] = False
    a1 = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                         columns=["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"])
    a1["cad"] = True
    a = pd.concat([a, a1], ignore_index=True)
    a = a.rename(columns={"GVKEY": "gvkey"})
    cadflag = a.groupby(["gvkey", "datadate"])["cad"].max().rename("cad_k").reset_index()
    a = dedupe(a.drop(columns=["cad"]), ["gvkey", "datadate"], "LINKPRIM")
    a = a.merge(cadflag, on=["gvkey", "datadate"], how="left").rename(columns={"cad_k": "cad"})
    a["dsum"] = a[["dlc", "dltt"]].sum(axis=1, min_count=1)
    a = to_usd_k(a, "dsum")
    a["dd"] = pd.to_datetime(a["datadate"]).map(pd.Timestamp.toordinal)
    a["u"] = midx(a["datadate"]) + 6
    a_rec = a[["gvkey", "dd", "u", "debt"]].copy()

    # ---------- quarterly ----------
    q = pd.read_parquet(IN + "ccm_quarterly.parquet",
                        columns=["GVKEY", "datadate", "rdq", "dlcq", "dlttq"])
    q["cad"] = False
    q1 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                         columns=["GVKEY", "datadate", "rdq", "dlttq"])
    q1["dlcq"] = np.nan
    q1["cad"] = True
    q = pd.concat([q, q1], ignore_index=True).rename(columns={"GVKEY": "gvkey"})
    cadq = q.groupby(["gvkey", "datadate"])["cad"].max().rename("cad_k").reset_index()
    q = dedupe(q.drop(columns=["cad"]), ["gvkey", "datadate"])
    q = q.merge(cadq, on=["gvkey", "datadate"], how="left").rename(columns={"cad_k": "cad"})
    # CAD quarterly has no dlcq -> debt missing (annual fallback used)
    q["dsum"] = q[["dlcq", "dlttq"]].sum(axis=1, min_count=1)
    q.loc[q["cad"].astype(bool), "dsum"] = np.nan
    q = to_usd_k(q, "dsum")
    qd = pd.to_datetime(q["datadate"])
    rd = pd.to_datetime(q["rdq"], errors="coerce")
    use_rd = rd.notna() & (rd >= qd)
    q["u"] = np.where(use_rd, rd.dt.year * 12 + rd.dt.month - 1,
                      midx(q["datadate"]) + 4).astype("int64")
    q["dd"] = qd.map(pd.Timestamp.toordinal)
    q_rec = q[["gvkey", "dd", "u", "debt"]].copy()

    # ---------- panel ----------
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["m"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype("int64")
    link = link.drop_duplicates(["cusip", "m"])

    eq = pd.read_parquet(IN + "supplied_equity.parquet")
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = (eq["date"].dt.year * 12 + eq["date"].dt.month - 1).astype("int64")
    eq = eq.drop_duplicates(["cusip", "m"])

    df = eq.merge(link[["cusip", "m", "gvkey"]], on=["cusip", "m"], how="left")
    df["date"] = (df["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")

    g = df[["gvkey", "m"]].dropna().drop_duplicates()
    g["gvkey"] = g["gvkey"].astype("int64")
    g = g.rename(columns={"m": "t"})

    qa = pick_latest(q_rec, g, 6).rename(columns={"debt": "debt_q"})
    aa = pick_latest(a_rec, g, 12).rename(columns={"debt": "debt_a"})
    g = g.merge(qa, on=["gvkey", "t"], how="left").merge(aa, on=["gvkey", "t"], how="left")
    g["F"] = g["debt_q"].where(g["debt_q"].notna(), g["debt_a"])
    g = g.rename(columns={"t": "m"})

    df["gvkey"] = df["gvkey"].astype("Int64")
    df = df.merge(g[["gvkey", "m", "F"]].astype({"gvkey": "Int64"}),
                  on=["gvkey", "m"], how="left")

    E = df["mcap"].astype(float).values
    F = df["F"].astype(float).values
    sE = df["sd_E"].astype(float).values
    mu = df["mu_E"].astype(float).values
    with np.errstate(all="ignore"):
        V = E + F
        sD = 0.05 + 0.25 * sE
        sV = E / V * sE + F / V * sD
        dd = (np.log(V / F) + (mu - 0.5 * sV ** 2)) / sV
    bad = ~((E > 0) & (F > 0) & (sE > 0) & np.isfinite(mu) & (sV > 0))
    dd = np.where(bad, np.nan, dd)
    dd = np.where(np.isfinite(dd), dd, np.nan)

    out = pd.DataFrame({"cusip": df["cusip"].astype(str).values,
                        "date": df["date"].values,
                        "value": dd.astype("float64")})
    out = out.drop_duplicates(["cusip", "date"])
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
