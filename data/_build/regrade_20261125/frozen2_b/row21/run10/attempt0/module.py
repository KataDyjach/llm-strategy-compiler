import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

ACOLS = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]
LCOLS = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]


def mi(s):
    return s.dt.year * 12 + s.dt.month - 1


def combine(df):
    df = df.copy()
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "datadate", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    items = g[ACOLS].first()
    items["datadate"] = g["datadate"].max()
    return items.reset_index()


def main():
    # ---------------- annual ----------------
    rd = ACOLS + ["GVKEY", "datadate", "fyear"]
    am = pd.read_parquet(IN + "ccm_annual.parquet", columns=rd + LCOLS[1:])
    ad = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=rd + LCOLS[1:] + ["curncd"])
    am["_ord"] = np.arange(len(am))
    ad["_ord"] = np.arange(len(ad))
    am["datadate"] = pd.to_datetime(am["datadate"])
    ad["datadate"] = pd.to_datetime(ad["datadate"])

    links = pd.concat([am[LCOLS], ad[LCOLS]], ignore_index=True).drop_duplicates()
    d1g = set(ad["GVKEY"].unique())
    am_use = am[~am["GVKEY"].isin(d1g)]
    cm = combine(am_use[rd + ["_ord"]])
    cm["acur"] = "USD"
    cd = combine(ad[rd + ["_ord"]])
    cd["acur"] = "CAD"
    ann = pd.concat([cm, cd], ignore_index=True)
    ann["GVKEY"] = ann["GVKEY"].astype("int64")
    ann["fyear"] = ann["fyear"].astype("int64")

    # ---------------- bank ----------------
    bm = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "datadate", "tcoe"])
    bd = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "curcd", "fyear", "datadate", "tcoe"])
    bm["bcur"] = "USD"
    bd["bcur"] = bd["curcd"].fillna("CAD")
    bd = bd.drop(columns=["curcd"])
    bdg = set(bd["GVKEY"].unique())
    bm = bm[~bm["GVKEY"].isin(bdg)]
    bm["_ord"] = np.arange(len(bm))
    bd["_ord"] = np.arange(len(bd))
    bank = pd.concat([bm, bd], ignore_index=True)
    bank = bank[bank["tcoe"].notna()].sort_values(["GVKEY", "fyear", "_ord"], kind="mergesort")
    bank = bank.drop_duplicates(["GVKEY", "fyear"], keep="first")
    bank = bank[["GVKEY", "fyear", "tcoe", "bcur"]]

    ann = ann.merge(bank, on=["GVKEY", "fyear"], how="left")

    # currency conversion of tcoe if needed
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fxw = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
    fxw["GBP"] = 1.0
    need = ann["tcoe"].notna() & (ann["bcur"] != ann["acur"])
    if need.any():
        ds = ann.loc[need, "datadate"].dt.strftime("%Y-%m-%d")
        src = ann.loc[need, "bcur"].values
        dst = ann.loc[need, "acur"].values
        rate = np.full(need.sum(), np.nan)
        for i, (d, s, t) in enumerate(zip(ds.values, src, dst)):
            try:
                rate[i] = fxw.at[d, t] / fxw.at[d, s]
            except Exception:
                rate[i] = np.nan
        ann.loc[need, "tcoe"] = ann.loc[need, "tcoe"].values * rate

    # ---------------- CRSP fallback ----------------
    nob = ann["tcoe"].isna() & (ann["sich"].isna() | (ann["sich"] <= 0))
    fb = ann.loc[nob, ["GVKEY", "fyear", "datadate"]].copy()
    ann["siccd"] = np.nan
    if len(fb):
        lk = links.copy()
        lk["ls"] = pd.to_datetime(lk["LINKDT"], errors="coerce")
        le = lk["LINKENDDT"].astype(object)
        le = le.where(~le.isin(["E"]), None)
        lk["le"] = pd.to_datetime(le, errors="coerce")
        lk["rank"] = np.where(lk["LINKPRIM"] == "P", 0, np.where(lk["LINKPRIM"] == "C", 1, 2))
        m = fb.reset_index().merge(lk, on="GVKEY", how="inner")
        ok = (m["ls"].isna() | (m["ls"] <= m["datadate"])) & (m["le"].isna() | (m["le"] >= m["datadate"]))
        m = m[ok].sort_values(["index", "rank", "LPERMNO"], kind="mergesort").drop_duplicates("index")
        m["ym"] = mi(m["datadate"])
        cr = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
        cr["ym"] = mi(pd.to_datetime(cr["MthCalDt"]))
        cr = cr[cr["SICCD"] > 0].drop_duplicates(["PERMNO", "ym"], keep="first")
        m = m.merge(cr.rename(columns={"PERMNO": "LPERMNO"})[["LPERMNO", "ym", "SICCD"]],
                    on=["LPERMNO", "ym"], how="left")
        ann.loc[m["index"].values, "siccd"] = m["SICCD"].values

    # ---------------- branch ----------------
    sic = ann["sich"].where(ann["sich"] > 0)
    sic = sic.fillna(ann["siccd"])
    isbank = ann["tcoe"].notna()
    fin = (sic >= 6000) & (sic <= 6799)
    branch = np.where(isbank, "bank", np.where(sic.isna(), "none", np.where(fin, "fin", "nonfin")))
    ann["branch"] = branch

    # ---------------- profitability ----------------
    pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
    be = (ann["seq"] - pref)
    be = be.where(ann["seq"].notna(), ann["ceq"])
    be = be.where(be.notna(), ann["at"] - ann["lt"] - pref)
    be = be.where(ann["seq"].notna() | ann["ceq"].notna() | (ann["at"].notna() & ann["lt"].notna()))
    ok_be = be > 0
    nonfin = (ann["revt"] - ann["cogs"]) / ann["at"].where(ann["at"] != 0)
    bankp = (ann["revt"] - ann["tcoe"] + ann["dp"]) / be.where(ok_be)
    finp = (ann["revt"] - ann["xt"] + ann["dp"]) / be.where(ok_be)
    prof = np.where(ann["branch"] == "nonfin", nonfin,
                    np.where(ann["branch"] == "bank", bankp,
                             np.where(ann["branch"] == "fin", finp, np.nan)))
    ann["prof"] = prof.astype(float)
    ann.loc[~np.isfinite(ann["prof"]), "prof"] = np.nan

    cur = ann[["GVKEY", "fyear", "datadate", "branch", "prof"]]
    lag = cur[["GVKEY", "fyear", "branch", "prof"]].copy()
    lag["fyear"] = lag["fyear"] + 5
    lag = lag.rename(columns={"branch": "branch_l", "prof": "prof_l"})
    cur = cur.merge(lag, on=["GVKEY", "fyear"], how="left")
    good = (cur["branch"] != "none") & (cur["branch"] == cur["branch_l"]) & cur["prof"].notna() & cur["prof_l"].notna()
    cur["diff"] = np.where(good, cur["prof"] - cur["prof_l"], np.nan)

    # ---------------- availability windows ----------------
    cur["a"] = mi(cur["datadate"]) + 6
    rec = cur[["GVKEY", "fyear", "a", "diff"]]
    parts = []
    for k in range(12):
        t = rec.copy()
        t["m"] = t["a"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "m", "a", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")[["GVKEY", "m", "diff"]]

    # ---------------- bond panel ----------------
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(lk["date"])
    lk["m"] = mi(d)
    lk["date"] = (d.dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()).astype("datetime64[ns]")
    lk["GVKEY"] = lk["gvkey"].astype("Int64")
    has = lk["GVKEY"].notna()
    lk["GVKEY"] = lk["GVKEY"].fillna(-1).astype("int64")
    lk = lk.merge(ex, on=["GVKEY", "m"], how="left")
    lk.loc[~has.values, "diff"] = np.nan
    res = lk[["cusip", "date", "diff"]].rename(columns={"diff": "value"})
    res["value"] = res["value"].astype("float64")
    res = res.drop_duplicates(["cusip", "date"], keep="first")
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet(OUT, index=False)


main()
