import numpy as np
import pandas as pd

IN = "/inputs/"


def mi_from_ts(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def expand(df, win):
    """df has gvkey, s (first usable month idx), dd (datadate ts), plus value cols.
    Return rows (gvkey, t, values) for months where the record is the newest usable one."""
    df = df.sort_values(["gvkey", "dd"], ascending=[True, False]).reset_index(drop=True)
    cm = df.groupby("gvkey")["s"].cummin()
    e = cm.groupby(df["gvkey"]).shift(1)
    e = e.fillna(1e9).astype("int64")
    # superseded when a newer record (greater datadate) becomes usable
    end = np.minimum(e.values - 1, df["s"].values + win - 1)
    n = (end - df["s"].values + 1).clip(min=0)
    idx = np.repeat(np.arange(len(df)), n)
    offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    out = df.iloc[idx].copy()
    out["t"] = df["s"].values[idx] + offs
    return out.drop(columns=["s", "dd"])


def to_num(a):
    return pd.to_numeric(a, errors="coerce")


def main():
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp("M")
    link["gvkey"] = link["gvkey"].astype("Int64")
    link = link.drop_duplicates(["cusip", "date"])

    eq = pd.read_parquet(IN + "supplied_equity.parquet")
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["date"] = pd.to_datetime(eq["date"]).dt.to_period("M").dt.to_timestamp("M")
    eq = eq.drop_duplicates(["cusip", "date"])

    bm = link.merge(eq, on=["cusip", "date"], how="left")
    bm["t"] = mi_from_ts(bm["date"])

    # FX: USD per CAD by month index
    fx = pd.read_parquet(IN + "fx_monthly.parquet")
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])].copy()
    fx["t"] = mi_from_ts(pd.to_datetime(fx["datadate"]))
    pv = fx.pivot_table(index="t", columns="tocurm", values="exratm", aggfunc="last")
    pv = pv.reindex(np.arange(pv.index.min(), max(pv.index.max(), bm["t"].max()) + 1)).ffill()
    usd_per_cad = (pv["USD"] / pv["CAD"]).rename("fxr").reset_index()

    # ---------- annual ----------
    a1 = pd.read_parquet(IN + "ccm_annual.parquet",
                         columns=["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"])
    a1["cad"] = False
    a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                         columns=["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"])
    a2["cad"] = True
    a = pd.concat([a1, a2], ignore_index=True)
    pr = {"P": 0, "C": 1, "J": 2, "N": 3}
    a["pr"] = a["LINKPRIM"].map(pr).fillna(9)
    a = a.sort_values("pr")
    a = a.groupby(["GVKEY", "datadate", "cad"], as_index=False).first()
    a["dd"] = pd.to_datetime(a["datadate"])
    both = a["dlc"].isna() & a["dltt"].isna()
    a["debt"] = np.where(both, np.nan, a["dlc"].fillna(0) + a["dltt"].fillna(0))
    a["gvkey"] = a["GVKEY"].astype("int64")
    a["s"] = mi_from_ts(a["dd"]) + 6
    a = a[["gvkey", "dd", "s", "debt", "cad"]]
    ae = expand(a, 12).rename(columns={"debt": "debt_a", "cad": "cad_a"})

    # ---------- quarterly ----------
    q1 = pd.read_parquet(IN + "ccm_quarterly.parquet",
                         columns=["GVKEY", "datadate", "rdq", "dlcq", "dlttq"])
    q1["cad"] = False
    q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                         columns=["GVKEY", "datadate", "rdq", "dlttq"])
    q2["dlcq"] = np.nan
    q2["cad"] = True
    q = pd.concat([q1, q2], ignore_index=True)
    q = q.groupby(["GVKEY", "datadate", "cad"], as_index=False).first()
    q["dd"] = pd.to_datetime(q["datadate"])
    q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
    ok = q["rd"].notna() & (q["rd"] >= q["dd"])
    s_rd = mi_from_ts(q["rd"].fillna(q["dd"]))
    s_4 = mi_from_ts(q["dd"]) + 4
    q["s"] = np.where(ok, s_rd, s_4).astype("int64")
    q["debt"] = np.where(q["dlcq"].notna() & q["dlttq"].notna(), q["dlcq"] + q["dlttq"], np.nan)
    q["gvkey"] = q["GVKEY"].astype("int64")
    q = q[["gvkey", "dd", "s", "debt", "cad"]]
    qe = expand(q, 6).rename(columns={"debt": "debt_q", "cad": "cad_q"})

    # ---------- merge ----------
    bm["gv"] = bm["gvkey"].astype("float64")
    has = bm["gv"].notna()
    b = bm[has].copy()
    b["gvkey"] = b["gv"].astype("int64")
    b = b.merge(ae, on=["gvkey", "t"], how="left")
    b = b.merge(qe, on=["gvkey", "t"], how="left")
    b = b.merge(usd_per_cad, on="t", how="left")

    use_q = b["debt_q"].notna()
    debt = np.where(use_q, b["debt_q"], b["debt_a"])
    cad = np.where(use_q, b["cad_q"].fillna(False).astype(bool), b["cad_a"].fillna(False).astype(bool))
    fxr = np.where(cad, b["fxr"].values, 1.0)
    F = debt * fxr * 1000.0  # USD thousands

    E = b["mcap"].values.astype(float)
    sE = b["sd_E"].values.astype(float)
    mu = b["mu_E"].values.astype(float)
    with np.errstate(all="ignore"):
        V = E + F
        sD = 0.05 + 0.25 * sE
        sV = E / V * sE + F / V * sD
        dd = (np.log(V / F) + (mu - 0.5 * sV ** 2)) / sV
    bad = ~((F > 0) & (E > 0) & (sE > 0) & np.isfinite(mu) & (sV > 0))
    dd = np.where(bad, np.nan, dd)
    dd = np.where(np.isfinite(dd), dd, np.nan)
    b["value"] = dd

    res = bm[["cusip", "date"]].merge(b[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
    res = res.drop_duplicates(["cusip", "date"])
    res["value"] = res["value"].astype("float64")
    res["date"] = pd.to_datetime(res["date"]).astype("datetime64[ns]")
    import os
    os.makedirs("/output", exist_ok=True)
    res[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)


main()
