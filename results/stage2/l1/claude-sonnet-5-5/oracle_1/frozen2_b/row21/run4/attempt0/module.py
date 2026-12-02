import os
import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"

ITEMS = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]


def mi(s):
    """datetime series -> integer month index"""
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def build_annual():
    cols = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT", "datadate", "fyear"] + ITEMS
    main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
    d1set = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1set)]
    df = pd.concat([d1, main], ignore_index=True)
    df["order"] = np.arange(len(df))
    df["datadate"] = pd.to_datetime(df["datadate"])
    return df


def combine(df):
    d = df.copy()
    d["prio"] = np.where(d["cogs"].notna(), 0, np.where(d["xt"].notna(), 1, 2))
    d = d.sort_values(["GVKEY", "fyear", "prio", "datadate", "order"], kind="mergesort")
    g = d.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[ITEMS].first()
    comb["datadate"] = g["datadate"].max()
    return comb.reset_index()


def build_tcoe():
    main = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
    d1 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
    d1set = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1set)]
    b = pd.concat([d1, main], ignore_index=True)
    b = b[b["tcoe"].notna()]
    b = b.groupby(["GVKEY", "fyear"], sort=False)["tcoe"].first().reset_index()
    return b


def crsp_fallback(comb_need, raw):
    """comb_need: rows (GVKEY, fyear, datadate) needing SIC. returns Series of siccd indexed like comb_need."""
    if len(comb_need) == 0:
        return pd.Series(dtype=float)
    lk = raw[["GVKEY", "LPERMNO", "LINKPRIM", "LINKDT", "LINKENDDT"]].drop_duplicates()
    lk = lk[lk["GVKEY"].isin(comb_need["GVKEY"].unique())].copy()
    lk["ls"] = pd.to_datetime(lk["LINKDT"], errors="coerce")
    le = lk["LINKENDDT"].where(~lk["LINKENDDT"].isin(["E"]), None)
    lk["le"] = pd.to_datetime(le, errors="coerce")
    lk["lprio"] = np.where(lk["LINKPRIM"] == "P", 0, np.where(lk["LINKPRIM"] == "C", 1, 2))
    n = comb_need[["GVKEY", "fyear", "datadate"]].copy()
    n["rid"] = np.arange(len(n))
    m = n.merge(lk, on="GVKEY", how="inner")
    ok = (m["ls"].isna() | (m["ls"] <= m["datadate"])) & (m["le"].isna() | (m["le"] >= m["datadate"]))
    m = m[ok].sort_values(["rid", "lprio", "LPERMNO"], kind="mergesort").drop_duplicates("rid")
    m["ym"] = mi(m["datadate"])
    cr = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
    cr = cr[cr["SICCD"].notna() & (cr["SICCD"] > 0)]
    cr["ym"] = mi(pd.to_datetime(cr["MthCalDt"]))
    cr = cr[["PERMNO", "ym", "SICCD"]].drop_duplicates(["PERMNO", "ym"], keep="first")
    m = m.merge(cr, left_on=["LPERMNO", "ym"], right_on=["PERMNO", "ym"], how="left")
    res = pd.Series(np.nan, index=np.arange(len(n)))
    res.loc[m["rid"].values] = m["SICCD"].values
    res.index = comb_need.index
    return res


def main():
    raw = build_annual()
    comb = combine(raw)
    tc = build_tcoe()
    comb = comb.merge(tc, on=["GVKEY", "fyear"], how="left")

    # branch
    branch = pd.Series(np.nan, index=comb.index)
    isbank = comb["tcoe"].notna()
    branch[isbank] = 1
    sich = comb["sich"]
    has_sich = (~isbank) & sich.notna()
    branch[has_sich] = np.where((sich[has_sich] >= 6000) & (sich[has_sich] <= 6799), 2, 0)
    need = (~isbank) & sich.isna()
    if need.any():
        sic = crsp_fallback(comb.loc[need], raw)
        ok = sic.notna()
        idx = sic.index[ok]
        branch.loc[idx] = np.where((sic[ok] >= 6000) & (sic[ok] <= 6799), 2, 0)
    comb["branch"] = branch

    pref = comb["pstkrv"].fillna(comb["pstkl"]).fillna(comb["pstk"]).fillna(0.0)
    be = (comb["seq"] - pref)
    be = be.where(comb["seq"].notna(), comb["ceq"])
    be = be.where(be.notna() | comb["seq"].notna() | comb["ceq"].notna(),
                  comb["at"] - comb["lt"] - pref)
    be = np.where(comb["seq"].notna(), comb["seq"] - pref,
                  np.where(comb["ceq"].notna(), comb["ceq"], comb["at"] - comb["lt"] - pref))
    be = pd.Series(be, index=comb.index)

    p_nf = (comb["revt"] - comb["cogs"]) / comb["at"].where(comb["at"] != 0)
    p_bank = (comb["revt"] - comb["tcoe"] + comb["dp"]) / be.where(be > 0)
    p_oth = (comb["revt"] - comb["xt"] + comb["dp"]) / be.where(be > 0)
    prof = pd.Series(np.nan, index=comb.index)
    prof = prof.where(comb["branch"] != 0, p_nf)
    prof = prof.where(comb["branch"] != 1, p_bank)
    prof = prof.where(comb["branch"] != 2, p_oth)
    prof = prof.replace([np.inf, -np.inf], np.nan)
    comb["prof"] = prof

    prev = comb[["GVKEY", "fyear", "prof", "branch"]].copy()
    prev["fyear"] = prev["fyear"] + 5
    prev = prev.rename(columns={"prof": "prof0", "branch": "branch0"})
    comb = comb.merge(prev, on=["GVKEY", "fyear"], how="left")
    valid = comb["prof"].notna() & comb["prof0"].notna() & comb["branch"].notna() & (comb["branch"] == comb["branch0"])
    comb["diff"] = np.where(valid, comb["prof"] - comb["prof0"], np.nan)

    # availability expansion
    comb["avail"] = mi(comb["datadate"]) + 6
    rec = comb[["GVKEY", "fyear", "avail", "diff"]]
    parts = []
    for k in range(12):
        t = rec.copy()
        t["mi"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "mi", "avail", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "mi"], keep="last")
    ex = ex[["GVKEY", "mi", "diff"]]

    # bonds
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["date"] = pd.to_datetime(lk["date"]).astype("datetime64[ns]")
    lk["mi"] = mi(lk["date"])
    lk["GVKEY"] = lk["gvkey"].astype("float64")
    ex["GVKEY"] = ex["GVKEY"].astype("float64")
    out = lk.merge(ex, on=["GVKEY", "mi"], how="left")
    out["date"] = (out["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    out = out.drop_duplicates(["cusip", "date"], keep="first")
    res = pd.DataFrame({"cusip": out["cusip"].astype(str).values,
                        "date": out["date"].values,
                        "value": out["diff"].astype("float64").values})
    os.makedirs(OUT, exist_ok=True)
    res.to_parquet(OUT + "result.parquet", index=False)


main()
