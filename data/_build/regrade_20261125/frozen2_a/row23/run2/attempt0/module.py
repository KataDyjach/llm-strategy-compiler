import numpy as np
import pandas as pd

IN = "/inputs/"


def mnum(s):
    s = pd.to_datetime(s)
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def dedupe(df, keys, prio=None):
    if prio is not None:
        df = df.assign(_p=df[prio].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4))
        df = df.sort_values(keys + ["_p"], kind="mergesort").drop(columns=["_p"])
    return df.groupby(keys, as_index=False, sort=False).first()


def build_events(df, start_col, window):
    """df has gvkey, datadate(m), start(m), debt. Keep records that become the newest."""
    df = df[df["debt"].notna() | True].copy()
    df = df.sort_values(["gvkey", "start", "dd"], kind="mergesort")
    prevmax = df.groupby("gvkey")["dd"].cummax()
    prevmax = prevmax.groupby(df["gvkey"]).shift(1)
    keep = prevmax.isna() | (df["dd"] > prevmax)
    return df[keep].reset_index(drop=True)


def lookup(pairs, ev, window, name):
    ev = ev[["gvkey", "start", "debt"]].sort_values("start", kind="mergesort")
    pairs = pairs.sort_values("m", kind="mergesort")
    out = pd.merge_asof(pairs, ev, left_on="m", right_on="start", by="gvkey",
                        direction="backward")
    ok = (out["m"] - out["start"]) <= (window - 1)
    out[name] = np.where(ok, out["debt"], np.nan)
    return out[["gvkey", "m", name]]


def main():
    # ---- FX: USD per CAD by month
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])].copy()
    fx["m"] = mnum(fx["datadate"])
    p = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="last")
    usdcad = (p["USD"] / p["CAD"]).dropna().rename("fxr").reset_index().sort_values("m")

    def to_usd(df, m_col):
        df = df.sort_values(m_col)
        df = pd.merge_asof(df, usdcad.rename(columns={"m": m_col}), on=m_col, direction="backward")
        return df

    # ---- Annual
    acols = ["GVKEY", "datadate", "dlc", "dltt"]
    a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols + ["LINKPRIM"])
    a1["fxflag"] = 0
    a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols + ["LINKPRIM"])
    a2["fxflag"] = 1
    a = pd.concat([a1, a2], ignore_index=True)
    a = dedupe(a, ["GVKEY", "datadate", "fxflag"], prio="LINKPRIM")
    a["dd"] = mnum(a["datadate"])
    a["debt"] = (a["dlc"] + a["dltt"]) * 1000.0
    a = to_usd(a, "dd")
    a["debt"] = np.where(a["fxflag"] == 1, a["debt"] * a["fxr"], a["debt"])
    a = a.rename(columns={"GVKEY": "gvkey"})
    a["start"] = a["dd"] + 6
    a = a[a["debt"].notna()]
    ev_a = build_events(a[["gvkey", "dd", "start", "debt"]], "start", 12)

    # ---- Quarterly
    q1 = pd.read_parquet(IN + "ccm_quarterly.parquet",
                         columns=["GVKEY", "datadate", "rdq", "dlcq", "dlttq"])
    q1["fxflag"] = 0
    q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                         columns=["GVKEY", "datadate", "rdq", "dlttq"])
    q2["dlcq"] = np.nan
    q2["fxflag"] = 1
    q = pd.concat([q1, q2], ignore_index=True)
    q = dedupe(q, ["GVKEY", "datadate", "fxflag"])
    q["dd"] = mnum(q["datadate"])
    dd_ts = pd.to_datetime(q["datadate"])
    rdq = pd.to_datetime(q["rdq"], errors="coerce")
    use_r = rdq.notna() & (rdq >= dd_ts)
    rm = (rdq.dt.year * 12 + rdq.dt.month - 1)
    q["start"] = np.where(use_r, rm, q["dd"] + 4).astype("int64")
    q["debt"] = (q["dlcq"] + q["dlttq"]) * 1000.0
    q = to_usd(q, "dd")
    q["debt"] = np.where(q["fxflag"] == 1, q["debt"] * q["fxr"], q["debt"])
    q = q.rename(columns={"GVKEY": "gvkey"})
    # newest-quarter selection is by fiscal quarter, regardless of debt availability
    ev_q = build_events(q[["gvkey", "dd", "start", "debt"]], "start", 6)

    # ---- Bond panel
    eq = pd.read_parquet(IN + "supplied_equity.parquet")
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = mnum(eq["date"])
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = mnum(lk["date"])
    lk = lk.drop_duplicates(["cusip", "m"])[["cusip", "m", "gvkey"]]
    eq = eq.drop_duplicates(["cusip", "m"])
    df = eq.merge(lk, on=["cusip", "m"], how="left")
    df["gvkey"] = df["gvkey"].astype("Int64")

    pairs = df.loc[df["gvkey"].notna(), ["gvkey", "m"]].drop_duplicates()
    pairs["gvkey"] = pairs["gvkey"].astype("int64")
    qd = lookup(pairs, ev_q, 6, "qdebt")
    ad = lookup(pairs, ev_a, 12, "adebt")
    pr = qd.merge(ad, on=["gvkey", "m"], how="outer")
    pr["debt"] = pr["qdebt"].where(pr["qdebt"].notna(), pr["adebt"])
    df["gvkey"] = df["gvkey"].astype("float64")
    pr["gvkey"] = pr["gvkey"].astype("float64")
    df = df.merge(pr[["gvkey", "m", "debt"]], on=["gvkey", "m"], how="left")

    # ---- Naive (Bharath-Shumway) one-year distance to default
    E = df["mcap"].astype(float)
    F = df["debt"].astype(float)
    sE = df["sd_E"].astype(float)
    mu = df["mu_E"].astype(float)
    ok = (E > 0) & (F > 0) & (sE > 0) & mu.notna()
    E = E.where(ok)
    F = F.where(ok)
    V = E + F
    sD = 0.05 + 0.25 * sE
    sV = E / V * sE + F / V * sD
    dd = (np.log(V / F) + (mu - 0.5 * sV ** 2)) / sV
    dd = dd.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame({"cusip": df["cusip"].astype(str),
                        "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
                        "value": dd.astype("float64")})
    out = out.drop_duplicates(["cusip", "date"])
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
