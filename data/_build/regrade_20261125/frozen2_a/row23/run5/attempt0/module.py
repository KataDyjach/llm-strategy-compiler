import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def pick_best(df, keys, debtcols, prefcol="LINKPRIM"):
    df = df.copy()
    df["_nn"] = df[debtcols].notna().sum(axis=1)
    if prefcol in df.columns:
        df["_pp"] = df[prefcol].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
    else:
        df["_pp"] = 0
    df = df.sort_values(keys + ["_nn", "_pp"], ascending=[True] * len(keys) + [False, True])
    return df.drop_duplicates(keys, keep="first")


def to_usd_factor(dates, curs, fxp):
    out = np.ones(len(dates))
    for i, (d, c) in enumerate(zip(dates, curs)):
        pass
    return out


def load_fx():
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["datadate"] = pd.to_datetime(fx["datadate"])
    fx["m"] = midx(fx["datadate"])
    p = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="last").sort_index()
    p = p.reindex(range(p.index.min(), p.index.max() + 1)).ffill()
    return p


def cad_factor(m, fxp):
    # USD per CAD = ex[USD]/ex[CAD]
    r = (fxp["USD"] / fxp["CAD"]) if ("USD" in fxp.columns and "CAD" in fxp.columns) else pd.Series(dtype=float)
    return pd.Series(m).map(r).values


def asof_records(rec, window):
    """rec: gvkey, um (usable month idx), dd (datadate), debt. Keep newest-datadate chain."""
    rec = rec.sort_values(["gvkey", "um", "dd"])
    # keep latest datadate per (gvkey, um)
    rec = rec.drop_duplicates(["gvkey", "um"], keep="last")
    rec["cm"] = rec.groupby("gvkey")["dd"].cummax()
    prev = rec.groupby("gvkey")["cm"].shift(1)
    rec = rec[prev.isna() | (rec["dd"] > prev)]
    return rec[["gvkey", "um", "debt"]].sort_values("um")


def main():
    fxp = load_fx()

    # ---------- annual ----------
    ac = ["dlc", "dltt"]
    a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=["GVKEY", "LINKPRIM", "datadate"] + ac)
    a1["cur"] = "USD"
    a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=["GVKEY", "LINKPRIM", "datadate", "curncd"] + ac)
    a2["cur"] = "CAD"
    a2 = a2.drop(columns=["curncd"])
    a = pd.concat([a1, a2], ignore_index=True)
    a = pick_best(a, ["GVKEY", "datadate"], ac)
    a["dd"] = pd.to_datetime(a["datadate"])
    a["m"] = midx(a["dd"])
    f = np.where(a["cur"] == "CAD", cad_factor(a["m"].values, fxp), 1.0)
    for c in ac:
        a[c] = a[c] * f
    ok = a[ac].notna().any(axis=1)
    a["debt"] = np.where(ok, a["dlc"].fillna(0) + 0.5 * a["dltt"].fillna(0), np.nan) * 1000.0
    ann = pd.DataFrame({"gvkey": a["GVKEY"].astype("int64"), "um": a["m"] + 6,
                        "dd": a["dd"], "debt": a["debt"]})
    ann = asof_records(ann, 12).rename(columns={"debt": "debt_a", "um": "um_a"})

    # ---------- quarterly ----------
    q1 = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=["GVKEY", "datadate", "rdq", "dlcq", "dlttq"])
    q1["cur"] = "USD"
    q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=["GVKEY", "datadate", "rdq", "dlttq"])
    q2["dlcq"] = np.nan
    q2["cur"] = "CAD"
    q = pd.concat([q1, q2], ignore_index=True)
    qc = ["dlcq", "dlttq"]
    q["_nn"] = q[qc].notna().sum(axis=1)
    q["dd"] = pd.to_datetime(q["datadate"])
    q["rdqd"] = pd.to_datetime(q["rdq"], errors="coerce")
    q = q.sort_values(["GVKEY", "dd", "_nn"], ascending=[True, True, False])
    q = q.drop_duplicates(["GVKEY", "dd"], keep="first")
    q["m"] = midx(q["dd"])
    f = np.where(q["cur"] == "CAD", cad_factor(q["m"].values, fxp), 1.0)
    for c in qc:
        q[c] = q[c] * f
    # dlcq absent -> debt unavailable from quarter (CAD file); need both for completeness
    okq = q["dlcq"].notna() | q["dlttq"].notna()
    okq = okq & q["dlcq"].notna()  # require current debt reported in quarterly
    q["debt"] = np.where(okq, q["dlcq"].fillna(0) + 0.5 * q["dlttq"].fillna(0), np.nan) * 1000.0
    valid_r = q["rdqd"].notna() & (q["rdqd"] >= q["dd"])
    q["um"] = np.where(valid_r, midx(q["rdqd"].fillna(q["dd"])), q["m"] + 4)
    qt = pd.DataFrame({"gvkey": q["GVKEY"].astype("int64"), "um": q["um"].astype("int64"),
                       "dd": q["dd"], "debt": q["debt"]})
    qt = asof_records(qt, 6).rename(columns={"debt": "debt_q", "um": "um_q"})

    # ---------- panel ----------
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = midx(pd.to_datetime(lk["date"]))
    lk = lk[["cusip", "m", "gvkey"]].drop_duplicates(["cusip", "m"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet")
    eq["cusip_o"] = eq["cusip"]
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["date"] = pd.to_datetime(eq["date"])
    eq["m"] = midx(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"])
    p = eq.merge(lk, on=["cusip", "m"], how="left")
    p["gvkey"] = p["gvkey"].astype("Int64")

    has = p["gvkey"].notna()
    pp = p[has].copy()
    pp["gvkey"] = pp["gvkey"].astype("int64")
    pp = pp.reset_index().rename(columns={"index": "_i"})
    pp = pp.sort_values("m")
    pp = pd.merge_asof(pp, ann.sort_values("um_a"), left_on="m", right_on="um_a", left_by="gvkey", right_by="gvkey")
    pp = pd.merge_asof(pp.sort_values("m"), qt.sort_values("um_q"), left_on="m", right_on="um_q",
                       left_by="gvkey", right_by="gvkey")
    pp["debt_a"] = pp["debt_a"].where((pp["m"] - pp["um_a"]) <= 11)
    pp["debt_q"] = pp["debt_q"].where((pp["m"] - pp["um_q"]) <= 5)
    F = pp["debt_q"].where(pp["debt_q"].notna(), pp["debt_a"])

    E = pp["mcap"].astype(float)
    sE = pp["sd_E"].astype(float)
    mu = pp["mu_E"].astype(float)
    sD = 0.05 + 0.25 * sE
    V = E + F
    sV = E / V * sE + F / V * sD
    dd = (np.log(V / F) + mu - 0.5 * sV ** 2) / sV
    good = (E > 0) & (F > 0) & (sE > 0) & (sV > 0)
    dd = dd.where(good)
    dd = dd.replace([np.inf, -np.inf], np.nan)

    p["value"] = np.nan
    p.loc[pp["_i"].values, "value"] = dd.values
    out = pd.DataFrame({"cusip": p["cusip_o"].astype(str), "date": p["date"].astype("datetime64[ns]"),
                        "value": p["value"].astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
