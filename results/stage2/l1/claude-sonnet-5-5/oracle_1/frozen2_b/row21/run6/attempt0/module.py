import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "dp", "ebitda", "ib", "invt", "lt",
         "mib", "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "xt", "sich"]


def midx(s):
    return s.dt.year * 12 + s.dt.month - 1


def load_family():
    cols = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT", "datadate", "fyear"] + ITEMS
    main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    main["curncd"] = "USD"
    d1["curncd"] = d1["curncd"].fillna("CAD")
    main = main[~main["GVKEY"].isin(set(d1["GVKEY"]))]
    df = pd.concat([d1, main], ignore_index=True)
    df["ord"] = np.arange(len(df))
    df["datadate"] = pd.to_datetime(df["datadate"])
    return df


def main():
    df = load_family()
    # links of the chosen family
    L = df[["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]].drop_duplicates().copy()
    L["ls"] = pd.to_datetime(L["LINKDT"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    le = L["LINKENDDT"].where(L["LINKENDDT"] != "E")
    L["le"] = pd.to_datetime(le, errors="coerce").fillna(pd.Timestamp("2200-01-01"))
    L["lp"] = L["LINKPRIM"].map({"P": 0, "C": 1}).fillna(2)

    # combine records
    prio = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["prio"] = prio
    df = df.sort_values(["GVKEY", "fyear", "prio", "datadate", "ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    C = g[ITEMS + ["curncd"]].first()
    C["datadate"] = g["datadate"].max()
    C = C.reset_index().rename(columns={"GVKEY": "gvkey"})
    C["datadate"] = pd.to_datetime(C["datadate"])

    # bank family
    bm = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
    bd = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe", "curcd"])
    bm["bcur"] = "USD"
    bd["bcur"] = bd["curcd"].fillna("CAD")
    bm = bm[~bm["GVKEY"].isin(set(bd["GVKEY"]))]
    bk = pd.concat([bd[["GVKEY", "fyear", "tcoe", "bcur"]], bm[["GVKEY", "fyear", "tcoe", "bcur"]]],
                   ignore_index=True)
    bk = bk[bk["tcoe"].notna()].drop_duplicates(["GVKEY", "fyear"], keep="first")
    bk = bk.rename(columns={"GVKEY": "gvkey"})
    C = C.merge(bk, on=["gvkey", "fyear"], how="left")
    C["bank"] = C["tcoe"].notna()

    # fx conversion of tcoe to annual currency
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["ym"] = pd.to_datetime(fx["datadate"]).dt.to_period("M")
    fx = fx.drop_duplicates(["ym", "tocurm"]).set_index(["tocurm", "ym"])["exratm"]
    fxd = fx.to_dict()
    need_conv = C["bank"] & (C["bcur"] != C["curncd"])
    if need_conv.any():
        sub = C[need_conv]
        ym = sub["datadate"].dt.to_period("M")
        def rate(cur):
            return np.array([1.0 if c == "GBP" else fxd.get((c, p), np.nan) for c, p in zip(cur, ym)])
        r = rate(sub["curncd"]) / rate(sub["bcur"])
        C.loc[need_conv, "tcoe"] = sub["tcoe"].values * r

    # CRSP fallback for industry
    C["siccrsp"] = np.nan
    need = C[(~C["bank"]) & C["sich"].isna()][["gvkey", "fyear", "datadate"]].copy()
    if len(need):
        need["k"] = np.arange(len(need))
        m = need.merge(L[["GVKEY", "LPERMNO", "ls", "le", "lp"]], left_on="gvkey", right_on="GVKEY")
        m = m[(m["ls"] <= m["datadate"]) & (m["datadate"] <= m["le"])]
        m = m.sort_values(["k", "lp", "LPERMNO"]).drop_duplicates("k")
        cr = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
        cr = cr[cr["SICCD"] > 0]
        cr["ym"] = pd.to_datetime(cr["MthCalDt"]).dt.to_period("M")
        cr = cr.drop_duplicates(["PERMNO", "ym"], keep="first")
        m["ym"] = m["datadate"].dt.to_period("M")
        m = m.merge(cr[["PERMNO", "ym", "SICCD"]], left_on=["LPERMNO", "ym"],
                    right_on=["PERMNO", "ym"], how="left")
        m = m[["gvkey", "fyear", "SICCD"]].dropna()
        m = m.rename(columns={"SICCD": "sc"}).drop_duplicates(["gvkey", "fyear"])
        C = C.merge(m, on=["gvkey", "fyear"], how="left")
        C["siccrsp"] = C["sc"]
        C = C.drop(columns="sc")

    sic = C["sich"].fillna(C["siccrsp"])
    branch = np.where(C["bank"], 1,
                      np.where(sic.isna(), np.nan, np.where((sic >= 6000) & (sic <= 6799), 2, 0)))
    C["branch"] = branch

    # profitability
    pref = C["pstkrv"].fillna(C["pstkl"]).fillna(C["pstk"]).fillna(0.0)
    be = np.where(C["seq"].notna(), C["seq"] - pref,
                  np.where(C["ceq"].notna(), C["ceq"], C["at"] - C["lt"] - pref))
    be = pd.Series(be, index=C.index)
    nonfin = np.where((C["at"].notna()) & (C["at"] != 0), (C["revt"] - C["cogs"]) / C["at"], np.nan)
    bankp = np.where(be > 0, (C["revt"] - C["tcoe"] + C["dp"]) / be, np.nan)
    othp = np.where(be > 0, (C["revt"] - C["xt"] + C["dp"]) / be, np.nan)
    prof = np.where(C["branch"] == 0, nonfin,
                    np.where(C["branch"] == 1, bankp, np.where(C["branch"] == 2, othp, np.nan)))
    C["prof"] = prof
    C.loc[~np.isfinite(C["prof"]), "prof"] = np.nan

    prior = C[["gvkey", "fyear", "prof", "branch"]].copy()
    prior["fyear"] = prior["fyear"] + 5
    prior = prior.rename(columns={"prof": "prof0", "branch": "branch0"})
    C = C.merge(prior, on=["gvkey", "fyear"], how="left")
    ok = C["prof"].notna() & C["prof0"].notna() & C["branch"].notna() & (C["branch"] == C["branch0"])
    C["val"] = np.where(ok, C["prof"] - C["prof0"], np.nan)

    # eligibility expansion
    C["avail"] = midx(C["datadate"]) + 6
    E = C[["gvkey", "fyear", "avail", "val"]]
    E = pd.concat([E.assign(month=E["avail"] + k) for k in range(12)], ignore_index=True)
    E = E.sort_values(["gvkey", "month", "avail", "fyear"]).drop_duplicates(["gvkey", "month"], keep="last")
    E = E[["gvkey", "month", "val"]]

    # bonds
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["date"] = pd.to_datetime(lk["date"]).astype("datetime64[ns]")
    lk = lk.drop_duplicates(["cusip", "date"])
    lk["month"] = midx(lk["date"])
    lk["gv"] = lk["gvkey"].astype("float64")
    lk = lk.merge(E.rename(columns={"gvkey": "gv"}).astype({"gv": "float64"}),
                  on=["gv", "month"], how="left")
    out = pd.DataFrame({
        "cusip": lk["cusip"].astype(str),
        "date": (lk["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
        "value": lk["val"].astype("float64"),
    })
    out.to_parquet(OUT, index=False)


main()
