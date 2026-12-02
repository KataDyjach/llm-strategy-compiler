import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def prep(df, has_cur):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"], errors="coerce")
    df = df[df["dd"].notna() & df["fyearq"].notna() & df["fqtr"].notna()]
    df["_pri"] = df["cogsq"].isna().astype(int)
    df = df.sort_values(["_pri", "_ord"], kind="stable")
    agg = {"fyearq": "first", "fqtr": "first", "niq": "first", "rdq": "first"}
    if has_cur:
        agg["curncdq"] = "first"
    g = df.groupby(["GVKEY", "dd"], sort=False).agg(agg).reset_index()
    if not has_cur:
        g["curncdq"] = "USD"
    else:
        g["curncdq"] = g["curncdq"].fillna("CAD")
    return g


def main():
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    link["tm"] = midx(pd.to_datetime(link["date"]))
    eq["tm"] = midx(pd.to_datetime(eq["date"]))
    link = link.drop_duplicates(["cusip", "tm"])[["cusip", "tm", "gvkey"]]
    eq = eq.drop_duplicates(["cusip", "tm"])
    eq["date"] = pd.to_datetime(eq["date"]).dt.to_period("M").dt.to_timestamp("M")
    base = eq.merge(link, on=["cusip", "tm"], how="left")
    maxm = int(base["tm"].max())
    gv_needed = set(base["gvkey"].dropna().astype("int64").unique())

    qm = pd.read_parquet(IN + "ccm_quarterly.parquet",
                         columns=["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "niq"])
    qd = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                         columns=["GVKEY", "datadate", "fyearq", "fqtr", "curncdq", "rdq", "cogsq", "niq"])
    d1set = set(qd["GVKEY"].unique())
    qm = qm[~qm["GVKEY"].isin(d1set)]
    q = pd.concat([prep(qm, False), prep(qd, True)], ignore_index=True)
    q = q[q["GVKEY"].isin(gv_needed)]
    q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
    q["dm"] = midx(q["dd"])
    ok = q["rd"].notna() & (q["rd"] >= q["dd"])
    q["u"] = np.where(ok, midx(q["rd"].fillna(q["dd"])), q["dm"] + 4)
    q["idx"] = 4 * q["fyearq"].astype("int64") + q["fqtr"].astype("int64")

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["m"] = midx(pd.to_datetime(fx["datadate"], errors="coerce"))
    fx["tocurm"] = fx["tocurm"].astype(str).str.strip().str.upper()
    fx = fx[fx["exratm"].notna()]
    fx = fx.drop_duplicates(["m", "tocurm"], keep="first")
    rate = {(m, c): r for m, c, r in zip(fx["m"], fx["tocurm"], fx["exratm"])}

    def getfx(m, c):
        c = str(c).strip().upper()
        if c == "USD":
            return 1.0
        a = rate.get((m, "USD"))
        b = rate.get((m, c))
        if a is None or b is None or b == 0:
            return np.nan
        return a / b

    pairs = q[["dm", "curncdq"]].drop_duplicates()
    fxmap = {(m, c): getfx(m, c) for m, c in zip(pairs["dm"], pairs["curncdq"])}
    q["fx"] = [fxmap[(m, c)] for m, c in zip(q["dm"], q["curncdq"])]

    q = q.sort_values(["GVKEY", "idx", "dd"], kind="stable")
    gk = q["GVKEY"].to_numpy()
    idxa = q["idx"].to_numpy()
    ua = q["u"].to_numpy()
    nia = q["niq"].to_numpy(dtype=float)
    fxa = q["fx"].to_numpy(dtype=float)
    uniq, starts = np.unique(gk, return_index=True)
    ends = list(starts[1:]) + [len(gk)]

    out_g, out_s, out_e, out_v = [], [], [], []
    for g, s, e in zip(uniq, starts, ends):
        idx = idxa[s:e]
        u = ua[s:e]
        ni = nia[s:e]
        fxg = fxa[s:e]
        n = e - s
        pos = np.empty(n, dtype=np.int64)
        prev = None
        for i in range(n):
            p = idx[i] if prev is None else max(idx[i], prev + 1)
            pos[i] = p
            prev = p
        ms = np.unique(u)
        for j, m in enumerate(ms):
            nz = np.flatnonzero(u <= m)
            new = nz[-1]
            p = pos[new]
            k = np.searchsorted(pos[nz], p - 3)
            sel = nz[k:]
            if len(sel) != 4:
                continue
            vals = ni[sel]
            if np.isnan(vals).any():
                continue
            v = vals.sum() * fxg[new]
            if not np.isfinite(v):
                continue
            nxt = ms[j + 1] - 1 if j + 1 < len(ms) else maxm
            end = min(nxt, u[new] + 5, maxm)
            if end >= m:
                out_g.append(g); out_s.append(m); out_e.append(end); out_v.append(v)

    if out_g:
        og = np.array(out_g, dtype="int64")
        os_ = np.array(out_s, dtype="int64")
        oe = np.array(out_e, dtype="int64")
        ov = np.array(out_v, dtype=float)
        ln = oe - os_ + 1
        rep = np.repeat(np.arange(len(og)), ln)
        off = np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln)
        exp = pd.DataFrame({"gvkey": og[rep], "tm": os_[rep] + off, "ni": ov[rep]})
        exp = exp.drop_duplicates(["gvkey", "tm"])
    else:
        exp = pd.DataFrame({"gvkey": np.array([], dtype="int64"),
                            "tm": np.array([], dtype="int64"), "ni": np.array([], dtype=float)})

    base["gvkey"] = base["gvkey"].astype("Int64")
    b = base.copy()
    b["gk"] = b["gvkey"].astype("float64")
    exp["gk"] = exp["gvkey"].astype("float64")
    b = b.merge(exp[["gk", "tm", "ni"]], on=["gk", "tm"], how="left")
    mc = b["mcap"].astype(float)
    mc = mc.where(mc.notna() & (mc != 0))
    b["value"] = (b["ni"] / (mc / 1000.0)).astype("float64")
    b.loc[~np.isfinite(b["value"]), "value"] = np.nan
    res = b[["cusip", "date", "value"]].copy()
    res["date"] = pd.to_datetime(res["date"]).astype("datetime64[ns]")
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
