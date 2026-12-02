import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(s):
    s = pd.to_datetime(s)
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def dedupe(df, keys):
    return df.groupby(keys, as_index=False, sort=False).first()


def select(rec, panel, window):
    """rec: gvkey, m0 (usable month idx), dd (datadate int), plus payload.
    panel: gvkey, m. Returns panel with payload of newest usable record
    (by datadate) if not expired."""
    rec = rec.sort_values(["gvkey", "m0", "dd"]).reset_index(drop=True)
    cm = rec.groupby("gvkey")["dd"].cummax()
    prev = cm.groupby(rec["gvkey"]).shift(1)
    keep = prev.isna() | (rec["dd"] > prev)
    rec = rec[keep].sort_values("m0")
    pn = panel.sort_values("m")
    out = pd.merge_asof(pn, rec, left_on="m", right_on="m0", by="gvkey",
                        direction="backward")
    expired = out["m"] > out["m0"] + window - 1
    return out, expired


def main():
    # ---------- FX ----------
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["m"] = midx(fx["datadate"])
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
    fxp = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="last").sort_index()
    full = pd.RangeIndex(fxp.index.min(), fxp.index.max() + 1)
    fxp = fxp.reindex(full).ffill()
    usd_per_cad = (fxp["USD"] / fxp["CAD"]).rename("fxc")
    usd_per_cad.index.name = "mfx"

    def conv(df, mcol):
        # multiply CAD debt by USD per CAD
        f = usd_per_cad.reindex(df[mcol].values).values
        return f

    # ---------- Annual ----------
    cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
    a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    a1["cad"] = False
    a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
    a2["cad"] = True
    a = pd.concat([a1, a2], ignore_index=True)
    a["pr"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
    a = a.sort_values("pr", kind="stable").drop(columns=["LINKPRIM", "pr"])
    a = dedupe(a, ["GVKEY", "datadate"])
    a["gvkey"] = a["GVKEY"].astype("int64")
    a["dd"] = pd.to_datetime(a["datadate"]).values.astype("datetime64[D]").astype("int64")
    a["mdd"] = midx(a["datadate"])
    a["m0"] = a["mdd"] + 6
    a["debt_a"] = a["dlc"] + a["dltt"]
    fxm = usd_per_cad.reindex(a["mdd"].values).values
    a["debt_a"] = np.where(a["cad"], a["debt_a"] * fxm, a["debt_a"]) * 1000.0
    a = a[["gvkey", "m0", "dd", "debt_a"]]

    # ---------- Quarterly ----------
    q1 = pd.read_parquet(IN + "ccm_quarterly.parquet",
                         columns=["GVKEY", "datadate", "rdq", "dlcq", "dlttq"])
    q1["cad"] = False
    q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                         columns=["GVKEY", "datadate", "rdq", "dlttq"])
    q2["dlcq"] = np.nan
    q2["cad"] = True
    q = pd.concat([q1, q2], ignore_index=True)
    q = dedupe(q, ["GVKEY", "datadate"])
    q["gvkey"] = q["GVKEY"].astype("int64")
    dd = pd.to_datetime(q["datadate"])
    rd = pd.to_datetime(q["rdq"], errors="coerce")
    q["dd"] = dd.values.astype("datetime64[D]").astype("int64")
    mdd = midx(q["datadate"])
    ok = rd.notna() & (rd >= dd)
    mrd = (rd.dt.year * 12 + rd.dt.month - 1)
    q["m0"] = np.where(ok, mrd, mdd + 4).astype("int64")
    q["debt_q"] = q["dlcq"] + q["dlttq"]
    fxm = usd_per_cad.reindex(mdd.values).values
    q["debt_q"] = np.where(q["cad"], q["debt_q"] * fxm, q["debt_q"]) * 1000.0
    q = q[["gvkey", "m0", "dd", "debt_q"]]

    # ---------- Panel ----------
    eq = pd.read_parquet(IN + "supplied_equity.parquet")
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = midx(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"])
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = midx(lk["date"])
    lk = lk.drop_duplicates(["cusip", "m"])[["cusip", "m", "gvkey"]]
    p = eq.merge(lk, on=["cusip", "m"], how="left")
    p["gv"] = p["gvkey"]
    has = p["gv"].notna()
    p["gvkey"] = p["gv"].fillna(-1).astype("int64")
    p["rid"] = np.arange(len(p))

    pg = p.loc[has, ["gvkey", "m"]].drop_duplicates()
    ra, ea = select(a, pg, 12)
    ra["debt_a"] = np.where(ea, np.nan, ra["debt_a"])
    ra = ra[["gvkey", "m", "debt_a"]]
    rq, eqq = select(q, pg, 6)
    rq["debt_q"] = np.where(eqq, np.nan, rq["debt_q"])
    rq = rq[["gvkey", "m", "debt_q"]]
    pg = pg.merge(ra, on=["gvkey", "m"], how="left").merge(rq, on=["gvkey", "m"], how="left")
    pg["F"] = pg["debt_q"].where(pg["debt_q"].notna(), pg["debt_a"])
    p = p.merge(pg[["gvkey", "m", "F"]], on=["gvkey", "m"], how="left")
    p.loc[~has.values[p["rid"].values] if False else (p["gv"].isna()), "F"] = np.nan

    E = p["mcap"].values.astype(float)
    s = p["sd_E"].values.astype(float)
    mu = p["mu_E"].values.astype(float)
    F = p["F"].values.astype(float)
    valid = (E > 0) & (s > 0) & (F > 0) & np.isfinite(E) & np.isfinite(s) & np.isfinite(mu) & np.isfinite(F)
    with np.errstate(all="ignore"):
        V = E + F
        sD = 0.05 + 0.25 * s
        sV = E / V * s + F / V * sD
        dtd = (np.log(V / F) + mu - 0.5 * sV ** 2) / sV
    dtd = np.where(valid & np.isfinite(dtd), dtd, np.nan)

    out = pd.DataFrame({
        "cusip": p["cusip"].astype(str).values,
        "date": pd.to_datetime(p["date"]).values.astype("datetime64[ns]"),
        "value": dtd.astype("float64"),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
