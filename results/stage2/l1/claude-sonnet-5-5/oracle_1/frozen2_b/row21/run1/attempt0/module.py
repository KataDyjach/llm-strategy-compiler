import numpy as np
import pandas as pd

INP = "/inputs/"
OUT = "/output/result.parquet"

ITEMS = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv",
         "revt", "seq", "xt", "sich"]


def mi_from_dt(s):
    return s.dt.year * 12 + s.dt.month - 1


def load_annual():
    cols = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT", "datadate", "fyear"] + ITEMS
    main = pd.read_parquet(INP + "ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=cols)
    d1set = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1set)]
    links = pd.concat([pd.read_parquet(INP + "ccm_annual.parquet",
                                       columns=["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]),
                       d1[["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]]],
                      ignore_index=True).drop_duplicates()
    a = pd.concat([main, d1], ignore_index=True)
    a["ord"] = np.arange(len(a))
    a["datadate"] = pd.to_datetime(a["datadate"])
    return a, d1set, links


def combine(a):
    a = a.copy()
    a["prio"] = np.where(a["cogs"].notna(), 0, np.where(a["xt"].notna(), 1, 2))
    a = a.sort_values(["GVKEY", "fyear", "prio", "datadate", "ord"], kind="mergesort")
    g = a.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[ITEMS].first()
    comb["datadate"] = g["datadate"].max()
    return comb.reset_index()


def load_bank():
    main = pd.read_parquet(INP + "ccm_bank.parquet", columns=["GVKEY", "fyear", "datadate", "tcoe"])
    d1 = pd.read_parquet(INP + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "datadate", "tcoe"])
    d1set = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1set)]
    b = pd.concat([main, d1], ignore_index=True)
    b = b[b["tcoe"].notna()]
    b = b.groupby(["GVKEY", "fyear"], sort=False).first().reset_index()
    b = b.rename(columns={"datadate": "bdate"})
    return b, d1set


def main():
    a, ann_d1, links = load_annual()
    rec = combine(a)
    bank, bank_d1 = load_bank()
    rec = rec.merge(bank, on=["GVKEY", "fyear"], how="left")

    # currency alignment of tcoe to annual currency
    fx = pd.read_parquet(INP + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fxd = {(d, c): r for d, c, r in zip(fx["datadate"], fx["tocurm"], fx["exratm"])}
    acur = np.where(rec["GVKEY"].isin(ann_d1), "CAD", "USD")
    bcur = np.where(rec["GVKEY"].isin(bank_d1), "CAD", "USD")
    need = (acur != bcur) & rec["tcoe"].notna()
    if need.any():
        bd = pd.to_datetime(rec["bdate"]).dt.strftime("%Y-%m-%d").values
        fac = np.ones(len(rec))
        for i in np.where(need)[0]:
            ra = fxd.get((bd[i], acur[i]))
            rb = fxd.get((bd[i], bcur[i]))
            if ra is not None and rb is not None and rb != 0:
                fac[i] = ra / rb
        rec["tcoe"] = rec["tcoe"] * fac

    # branch determination
    sich = rec["sich"].where(rec["sich"] > 0)
    rec["sic_use"] = sich
    need_c = rec["tcoe"].isna() & rec["sic_use"].isna()
    if need_c.any():
        q = rec.loc[need_c, ["GVKEY", "fyear", "datadate"]].copy()
        lk = links.copy()
        lk["ldt"] = pd.to_datetime(lk["LINKDT"], errors="coerce")
        lk["lend"] = pd.to_datetime(lk["LINKENDDT"].where(lk["LINKENDDT"] != "E"), errors="coerce")
        m = q.merge(lk, on="GVKEY", how="inner")
        ok = (m["ldt"].isna() | (m["ldt"] <= m["datadate"])) & \
             (m["lend"].isna() | (m["datadate"] <= m["lend"]))
        m = m[ok].copy()
        m["rk"] = np.where(m["LINKPRIM"] == "P", 0, np.where(m["LINKPRIM"] == "C", 1, 2))
        m = m.sort_values(["GVKEY", "fyear", "rk", "LPERMNO"]).drop_duplicates(["GVKEY", "fyear"])
        crsp = pd.read_parquet(INP + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
        crsp = crsp[crsp["SICCD"] > 0].copy()
        d = pd.to_datetime(crsp["MthCalDt"])
        crsp["mi"] = mi_from_dt(d)
        crsp = crsp.drop_duplicates(["PERMNO", "mi"], keep="first")
        m["mi"] = mi_from_dt(m["datadate"])
        m = m.merge(crsp[["PERMNO", "mi", "SICCD"]], left_on=["LPERMNO", "mi"],
                    right_on=["PERMNO", "mi"], how="left")
        m = m[["GVKEY", "fyear", "SICCD"]]
        rec = rec.merge(m, on=["GVKEY", "fyear"], how="left")
        rec["sic_use"] = rec["sic_use"].fillna(rec["SICCD"].astype(float))
        rec = rec.drop(columns=["SICCD"])

    sic = rec["sic_use"]
    branch = np.full(len(rec), -1)
    fin = (sic >= 6000) & (sic <= 6799)
    branch = np.where(sic.notna(), np.where(fin, 2, 0), -1)
    branch = np.where(rec["tcoe"].notna(), 1, branch)
    rec["branch"] = branch

    pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
    be = np.where(rec["seq"].notna(), rec["seq"] - pref,
                  np.where(rec["ceq"].notna(), rec["ceq"],
                           rec["at"] - rec["lt"] - pref))
    be = pd.Series(be, index=rec.index)
    be_ok = be.notna() & (be > 0)

    nf = (rec["revt"] - rec["cogs"]) / rec["at"].where(rec["at"] != 0)
    bk = (rec["revt"] - rec["tcoe"] + rec["dp"]) / be.where(be_ok)
    of = (rec["revt"] - rec["xt"] + rec["dp"]) / be.where(be_ok)
    prof = np.where(rec["branch"] == 0, nf,
                    np.where(rec["branch"] == 1, bk,
                             np.where(rec["branch"] == 2, of, np.nan)))
    rec["prof"] = pd.Series(prof, index=rec.index).replace([np.inf, -np.inf], np.nan)

    # prior-year profitability
    prev = rec[["GVKEY", "fyear", "prof", "branch"]].copy()
    prev["fyear"] = prev["fyear"] + 5
    prev = prev.rename(columns={"prof": "prof0", "branch": "branch0"})
    rec = rec.merge(prev, on=["GVKEY", "fyear"], how="left")
    good = rec["prof"].notna() & rec["prof0"].notna() & (rec["branch"] == rec["branch0"]) & (rec["branch"] >= 0)
    rec["chg"] = np.where(good, rec["prof"] - rec["prof0"], np.nan)

    # availability expansion
    rec["avail"] = mi_from_dt(rec["datadate"]) + 6
    base = rec[["GVKEY", "fyear", "avail", "chg"]]
    parts = []
    for k in range(12):
        p = base.copy()
        p["mi"] = p["avail"] + k
        parts.append(p)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "mi", "avail", "fyear"], ascending=[True, True, False, False])
    ex = ex.drop_duplicates(["GVKEY", "mi"], keep="first")[["GVKEY", "mi", "chg"]]

    lk = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(lk["date"])
    lk["mi"] = mi_from_dt(d)
    lk["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    lk["GVKEY"] = lk["gvkey"].astype("Int64")
    has = lk["GVKEY"].notna()
    lk["GVKEY"] = lk["GVKEY"].fillna(-1).astype("int64")
    out = lk.merge(ex, on=["GVKEY", "mi"], how="left")
    out["value"] = np.where(has.values if len(out) == len(has) else out["GVKEY"] >= 0,
                            out["chg"], np.nan).astype("float64")
    out = out[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"], keep="first")
    out["value"] = out["value"].astype("float64")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet(OUT, index=False)


main()
