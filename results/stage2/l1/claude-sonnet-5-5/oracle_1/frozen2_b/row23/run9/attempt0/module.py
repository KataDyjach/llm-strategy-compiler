import numpy as np
import pandas as pd
import os

IN = "/inputs/"


def midx(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


# ---------------- FX ----------------
def build_fx():
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["datadate"] = pd.to_datetime(fx["datadate"], errors="coerce")
    fx = fx.dropna(subset=["datadate"])
    fx["m"] = midx(fx["datadate"])
    fx["tocurm"] = fx["tocurm"].astype(str).str.strip().str.upper()
    fx = fx[fx["exratm"].notna()]
    first = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().reset_index()
    usd = first[first["tocurm"] == "USD"][["m", "exratm"]].rename(columns={"exratm": "usd"})
    oth = first.merge(usd, on="m", how="inner")
    oth = oth[oth["exratm"] > 0]
    oth["fx"] = oth["usd"] / oth["exratm"]
    return oth[["m", "tocurm", "fx"]].rename(columns={"tocurm": "cur"})


def apply_fx(df, mcol, curcol, fxt):
    cur = df[curcol].astype(object)
    cur = cur.where(cur.notna(), "USD").astype(str).str.strip().str.upper()
    tmp = pd.DataFrame({"m": df[mcol].values, "cur": cur.values})
    tmp = tmp.merge(fxt, on=["m", "cur"], how="left")
    f = tmp["fx"].values.astype(float)
    f = np.where(cur.values == "USD", 1.0, f)
    return f


# ---------------- annual ----------------
def annual_family(path, d1):
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
    if d1:
        cols.append("curncd")
    df = pd.read_parquet(IN + path, columns=cols)
    df["datadate"] = pd.to_datetime(df["datadate"], errors="coerce")
    df["orig"] = np.arange(len(df))
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "datadate", "orig"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    items = ["dlc", "dltt"] + (["curncd"] if d1 else [])
    res = g[items].first()
    res["datadate"] = g["datadate"].max()
    res = res.reset_index()
    if not d1:
        res["curncd"] = "USD"
    else:
        res["curncd"] = res["curncd"].fillna("CAD")
    res = res.dropna(subset=["datadate"])
    return res


# ---------------- quarterly ----------------
def quarterly_family(path, d1):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlttq"]
    if not d1:
        cols.append("dlcq")
    else:
        cols.append("curncdq")
    df = pd.read_parquet(IN + path, columns=cols)
    if d1:
        df["dlcq"] = np.nan
    else:
        df["curncdq"] = "USD"
    df["datadate"] = pd.to_datetime(df["datadate"], errors="coerce")
    df["rdq"] = pd.to_datetime(df["rdq"], errors="coerce")
    df = df[df["datadate"].notna() & df["fyearq"].notna() & df["fqtr"].notna()].copy()
    df["orig"] = np.arange(len(df))
    df["prio"] = np.where(df["cogsq"].notna(), 0, 1)
    df = df.sort_values(["GVKEY", "datadate", "prio", "orig"], kind="mergesort")
    g = df.groupby(["GVKEY", "datadate"], sort=False)
    res = g[["rdq", "dlcq", "dlttq", "curncdq"]].first()
    fq = g[["fyearq", "fqtr"]].nth(0)
    if "GVKEY" in fq.columns:
        fq = fq.set_index(["GVKEY", "datadate"]) if "datadate" in fq.columns else fq
    firstrows = df.drop_duplicates(["GVKEY", "datadate"], keep="first").set_index(["GVKEY", "datadate"])
    res["fyearq"] = firstrows["fyearq"].reindex(res.index).values
    res["fqtr"] = firstrows["fqtr"].reindex(res.index).values
    res = res.reset_index()
    if d1:
        res["curncdq"] = res["curncdq"].fillna("CAD")
    return res


def main():
    fxt = build_fx()

    # ---- annual table
    a_main = annual_family("ccm_annual.parquet", False)
    a_d1 = annual_family("ccm_annual_d1.parquet", True)
    a_main = a_main[~a_main["GVKEY"].isin(set(a_d1["GVKEY"]))]
    ann = pd.concat([a_main, a_d1], ignore_index=True)
    ann["mend"] = midx(ann["datadate"])
    ann["avail"] = ann["mend"] + 6
    ann["fx_a"] = apply_fx(ann, "mend", "curncd", fxt)
    ann = ann.sort_values(["GVKEY", "avail", "fyear"])
    ann = ann.drop_duplicates(["GVKEY", "avail"], keep="last")
    ann = ann.rename(columns={"GVKEY": "gvkey", "dlc": "a_dlc", "dltt": "a_dltt"})
    ann = ann[["gvkey", "avail", "a_dlc", "a_dltt", "fx_a"]].sort_values("avail").reset_index(drop=True)

    # ---- quarterly table
    q_main = quarterly_family("ccm_quarterly.parquet", False)
    q_d1 = quarterly_family("ccm_quarterly_d1.parquet", True)
    q_main = q_main[~q_main["GVKEY"].isin(set(q_d1["GVKEY"]))]
    q = pd.concat([q_main, q_d1], ignore_index=True)
    q["mend"] = midx(q["datadate"])
    use_rdq = q["rdq"].notna() & (q["rdq"] >= q["datadate"])
    q["avail"] = np.where(use_rdq, midx(q["rdq"].fillna(q["datadate"])), q["mend"] + 4)
    q["fx_q"] = apply_fx(q, "mend", "curncdq", fxt)
    days = (q["datadate"] - pd.Timestamp("1900-01-01")).dt.days.astype("int64")
    q["rank"] = (4 * q["fyearq"].astype("int64") + q["fqtr"].astype("int64")) * 100000 + days
    q = q.sort_values(["GVKEY", "avail", "rank"], kind="mergesort").reset_index(drop=True)
    q["cmax"] = q.groupby("GVKEY")["rank"].cummax()
    isbest = (q["rank"] == q["cmax"]).values
    pos = pd.Series(np.where(isbest, np.arange(len(q)), np.nan))
    pos = pos.groupby(q["GVKEY"].values).ffill().astype("int64").values
    qt = pd.DataFrame({
        "gvkey": q["GVKEY"].values,
        "avail_row": q["avail"].values,
        "q_avail": q["avail"].values[pos],
        "q_dlc": q["dlcq"].values[pos],
        "q_dltt": q["dlttq"].values[pos],
        "fx_q": q["fx_q"].values[pos],
    }).sort_values("avail_row", kind="mergesort").reset_index(drop=True)

    # ---- observations
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap", "sd_E", "mu_E"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
    eq["m"] = midx(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"], keep="first").reset_index(drop=True)

    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = midx(pd.to_datetime(lk["date"]))
    lk = lk.dropna(subset=["gvkey"])
    lk["gvkey"] = lk["gvkey"].astype("int64")
    lk = lk.drop_duplicates(["cusip", "m"], keep="first")[["cusip", "m", "gvkey"]]

    eq = eq.merge(lk, on=["cusip", "m"], how="left")

    obs = eq.loc[eq["gvkey"].notna(), ["gvkey", "m"]].drop_duplicates()
    obs["gvkey"] = obs["gvkey"].astype("int64")
    obs = obs.sort_values("m").reset_index(drop=True)

    o = pd.merge_asof(obs, ann, left_on="m", right_on="avail", by="gvkey", direction="backward")
    okA = o["avail"].notna() & (o["m"] <= o["avail"] + 11)
    for c in ["a_dlc", "a_dltt", "fx_a"]:
        o[c] = o[c].where(okA)
    o = o.drop(columns=["avail"])
    o = o.sort_values("m").reset_index(drop=True)
    o = pd.merge_asof(o, qt, left_on="m", right_on="avail_row", by="gvkey", direction="backward")
    okQ = o["q_avail"].notna() & (o["m"] <= o["q_avail"] + 5)
    for c in ["q_dlc", "q_dltt", "fx_q"]:
        o[c] = o[c].where(okQ)

    # default point
    qdlc = o["q_dlc"].copy()
    sub = qdlc.isna() & o["q_dltt"].notna()
    qdlc = qdlc.where(~sub, o["a_dlc"])
    qdp = qdlc.fillna(0.0) + 0.5 * o["q_dltt"].fillna(0.0)
    qdp = qdp.where(qdlc.notna() | o["q_dltt"].notna())
    qdp = qdp * o["fx_q"]
    adp = o["a_dlc"].fillna(0.0) + 0.5 * o["a_dltt"].fillna(0.0)
    adp = adp.where(o["a_dlc"].notna() | o["a_dltt"].notna())
    adp = adp * o["fx_a"]
    use_q = qdp.notna() & (qdp > 0)
    dp = qdp.where(use_q, adp)
    dp = dp.where(dp > 0)
    o["dp"] = dp
    o = o[["gvkey", "m", "dp"]]

    eq["gvkey"] = eq["gvkey"].astype("Int64")
    o["gvkey"] = o["gvkey"].astype("Int64")
    r = eq.merge(o, on=["gvkey", "m"], how="left")

    E = r["mcap"] / 1000.0
    E = E.where(E > 0)
    D = r["dp"]
    sE = r["sd_E"]
    mu = r["mu_E"]
    sD = 0.05 + 0.25 * sE
    sA = (E * sE + D * sD) / (E + D)
    with np.errstate(all="ignore"):
        dd = (np.log((E + D) / D) + mu - sA ** 2 / 2.0) / sA
    dd = dd.where(sA > 0)
    dd = dd.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame({"cusip": r["cusip"].astype(str), "date": r["date"],
                        "value": dd.astype("float64")})
    out = out.drop_duplicates(["cusip", "date"], keep="first")
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
