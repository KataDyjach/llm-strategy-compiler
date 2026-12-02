import numpy as np
import pandas as pd

IN = "/inputs/"

def fam(main, d1):
    g = set(d1["GVKEY"].unique())
    m = main[~main["GVKEY"].isin(g)]
    return pd.concat([m, d1], ignore_index=True)

def mi(s):
    return s.dt.year * 12 + s.dt.month - 1

def main():
    items = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]
    linkc = ["LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]
    cols = ["GVKEY", "datadate", "fyear"] + linkc + items
    a_main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    a_d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
    a_main["ord"] = np.arange(len(a_main))
    a_d1["ord"] = np.arange(len(a_d1))
    A = fam(a_main, a_d1)
    A["dd"] = pd.to_datetime(A["datadate"])

    # links
    L = A[["GVKEY"] + linkc].drop_duplicates().copy()
    L["ls"] = pd.to_datetime(L["LINKDT"], errors="coerce")
    le = L["LINKENDDT"].where(L["LINKENDDT"] != "E")
    L["le"] = pd.to_datetime(le, errors="coerce")
    L["pr"] = np.where(L["LINKPRIM"] == "P", 0, np.where(L["LINKPRIM"] == "C", 1, 2))

    # combine annual
    A["prio"] = np.where(A["cogs"].notna(), 0, np.where(A["xt"].notna(), 1, 2))
    A = A.sort_values(["prio", "dd", "ord"], kind="mergesort")
    g = A.groupby(["GVKEY", "fyear"], sort=False)
    R = g[items].first()
    R["dd"] = g["dd"].max()
    R = R.reset_index()

    # bank
    b_main = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
    b_d1 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
    B = fam(b_main, b_d1)
    B = B.dropna(subset=["tcoe"])
    B = B.groupby(["GVKEY", "fyear"], sort=False)["tcoe"].first().reset_index()
    R = R.merge(B, on=["GVKEY", "fyear"], how="left")

    # CRSP fallback
    need = R[R["tcoe"].isna() & ~(R["sich"] > 0)][["GVKEY", "fyear", "dd"]].copy()
    need["rid"] = np.arange(len(need))
    m = need.merge(L, on="GVKEY", how="inner")
    ok = (m["ls"].isna() | (m["ls"] <= m["dd"])) & (m["le"].isna() | (m["le"] >= m["dd"]))
    m = m[ok].sort_values(["rid", "pr", "LPERMNO"], kind="mergesort").drop_duplicates("rid")
    cr = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
    cr = cr[cr["SICCD"] > 0].copy()
    cr["mk"] = mi(pd.to_datetime(cr["MthCalDt"]))
    cr = cr.drop_duplicates(["PERMNO", "mk"], keep="first")[["PERMNO", "mk", "SICCD"]]
    m["mk"] = mi(m["dd"])
    m = m.merge(cr, left_on=["LPERMNO", "mk"], right_on=["PERMNO", "mk"], how="inner")
    fb = m[["GVKEY", "fyear", "SICCD"]]
    R = R.merge(fb, on=["GVKEY", "fyear"], how="left")
    sic = R["sich"].where(R["sich"] > 0)
    sic = sic.fillna(R["SICCD"])
    isbank = R["tcoe"].notna()
    fin = (sic >= 6000) & (sic <= 6799)
    branch = np.where(isbank, 1, np.where(sic.isna(), -1, np.where(fin, 2, 0)))
    R["branch"] = branch

    # profitability
    pref = R["pstkrv"].fillna(R["pstkl"]).fillna(R["pstk"]).fillna(0.0)
    be = (R["seq"] - pref).where(R["seq"].notna())
    be = be.fillna(R["ceq"])
    be = be.fillna(R["at"] - R["lt"] - pref)
    nf = (R["revt"] - R["cogs"]) / R["at"].where(R["at"] != 0)
    bk = (R["revt"] - R["tcoe"] + R["dp"]) / be.where(be > 0)
    of = (R["revt"] - R["xt"] + R["dp"]) / be.where(be > 0)
    p = np.where(branch == 0, nf, np.where(branch == 1, bk, np.where(branch == 2, of, np.nan)))
    R["prof"] = p.astype(float)
    R.loc[~np.isfinite(R["prof"]), "prof"] = np.nan

    prev = R[["GVKEY", "fyear", "prof", "branch"]].copy()
    prev["fyear"] = prev["fyear"] + 5
    prev = prev.rename(columns={"prof": "prof0", "branch": "branch0"})
    R = R.merge(prev, on=["GVKEY", "fyear"], how="left")
    val = R["prof"] - R["prof0"]
    val = val.where((R["branch"] == R["branch0"]) & (R["branch"] >= 0))
    R["val"] = val
    R["a"] = mi(R["dd"]) + 6

    # expand
    Rr = R[["GVKEY", "fyear", "a", "val"]]
    parts = []
    for k in range(12):
        t = Rr.copy()
        t["per"] = t["a"] + k
        parts.append(t)
    E = pd.concat(parts, ignore_index=True)
    E = E.sort_values(["GVKEY", "per", "a", "fyear"], ascending=[True, True, False, False], kind="mergesort")
    E = E.drop_duplicates(["GVKEY", "per"], keep="first")[["GVKEY", "per", "val"]]

    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(lk["date"]).astype("datetime64[ns]")
    lk["per"] = mi(d)
    lk["date"] = d + pd.offsets.MonthEnd(0)
    lk["GVKEY"] = lk["gvkey"].astype("float64")
    E["GVKEY"] = E["GVKEY"].astype("float64")
    out = lk.merge(E, on=["GVKEY", "per"], how="left")
    res = pd.DataFrame({"cusip": out["cusip"].astype(str),
                        "date": out["date"].astype("datetime64[ns]"),
                        "value": out["val"].astype("float64")})
    res = res.drop_duplicates(["cusip", "date"], keep="first")
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)

main()
