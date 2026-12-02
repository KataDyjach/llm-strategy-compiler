import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "dp", "ebitda", "ib", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "xt", "sich"]
LINKC = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]


def family(main, d1):
    d1g = set(d1["GVKEY"].unique())
    m = main[~main["GVKEY"].isin(d1g)]
    return pd.concat([m, d1], ignore_index=True)


def main():
    # ---------- annual ----------
    cols = LINKC + ["datadate", "fyear"] + ITEMS
    a_main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    a_d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)

    # link records (main and D1)
    lk = pd.concat([a_main[LINKC], a_d1[LINKC]], ignore_index=True).drop_duplicates()
    lk["ls"] = pd.to_datetime(lk["LINKDT"], errors="coerce")
    lk["le"] = pd.to_datetime(lk["LINKENDDT"], errors="coerce")  # 'E' -> NaT (open)
    lk["pr"] = np.where(lk["LINKPRIM"] == "P", 0, np.where(lk["LINKPRIM"] == "C", 1, 2))
    lk = lk[["GVKEY", "LPERMNO", "ls", "le", "pr"]]

    a_main["ord"] = np.arange(len(a_main))
    a_d1["ord"] = np.arange(len(a_d1))
    a_main = a_main[~a_main["GVKEY"].isin(set(a_d1["GVKEY"].unique()))]
    A = pd.concat([a_main, a_d1], ignore_index=True)
    A = A.drop(columns=LINKC)
    A["prio"] = np.where(A["cogs"].notna(), 0, np.where(A["xt"].notna(), 1, 2))
    A = A.sort_values(["GVKEY", "fyear", "prio", "datadate"], kind="mergesort")
    # file order within equal datadate: stable sort keeps concat order (main then d1 are disjoint per gvkey)
    g = A.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[ITEMS].first()
    comb["datadate"] = g["datadate"].max()
    comb = comb.reset_index()
    comb["dd"] = pd.to_datetime(comb["datadate"])

    # ---------- bank ----------
    b_main = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
    b_d1 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
    B = family(b_main, b_d1)
    B = B[B["tcoe"].notna()].drop_duplicates(["GVKEY", "fyear"], keep="first")
    comb = comb.merge(B[["GVKEY", "fyear", "tcoe"]], on=["GVKEY", "fyear"], how="left")

    # ---------- CRSP fallback ----------
    need = comb["tcoe"].isna() & comb["sich"].isna()
    nd = comb.loc[need, ["GVKEY", "fyear", "dd"]].reset_index(drop=True)
    siccd = pd.Series(np.nan, index=nd.index)
    if len(nd):
        m = nd.reset_index().merge(lk, on="GVKEY", how="inner")
        ok = ((m["ls"].isna()) | (m["ls"] <= m["dd"])) & ((m["le"].isna()) | (m["le"] >= m["dd"]))
        m = m[ok].sort_values(["index", "pr", "LPERMNO"])
        m = m.drop_duplicates("index", keep="first")
        cr = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
        cr = cr[cr["SICCD"] > 0].copy()
        cr["ym"] = cr["MthCalDt"].str[:7]
        cr = cr.drop_duplicates(["PERMNO", "ym"], keep="first")
        m["ym"] = m["dd"].dt.strftime("%Y-%m")
        m = m.merge(cr[["PERMNO", "ym", "SICCD"]], left_on=["LPERMNO", "ym"],
                    right_on=["PERMNO", "ym"], how="left")
        siccd.loc[m["index"].values] = m["SICCD"].values
    comb["siccd"] = np.nan
    comb.loc[comb.index[need], "siccd"] = siccd.values

    # ---------- branch ----------
    sic = comb["sich"].where(comb["sich"].notna(), comb["siccd"])
    isfin = (sic >= 6000) & (sic <= 6799)
    branch = np.where(comb["tcoe"].notna(), 1, np.where(sic.isna(), -1, np.where(isfin, 2, 0)))
    comb["branch"] = branch

    # ---------- profitability ----------
    pref = comb["pstkrv"].where(comb["pstkrv"].notna(), comb["pstkl"])
    pref = pref.where(pref.notna(), comb["pstk"]).fillna(0.0)
    be = (comb["seq"] - pref)
    be = be.where(comb["seq"].notna(), comb["ceq"])
    be = be.where(be.notna(), comb["at"] - comb["lt"] - pref)
    be = be.where(be > 0)
    nonfin = (comb["revt"] - comb["cogs"]) / comb["at"].where(comb["at"] != 0)
    bank = (comb["revt"] - comb["tcoe"] + comb["dp"]) / be
    ofin = (comb["revt"] - comb["xt"] + comb["dp"]) / be
    prof = np.where(comb["branch"] == 0, nonfin, np.where(comb["branch"] == 1, bank,
                    np.where(comb["branch"] == 2, ofin, np.nan)))
    comb["prof"] = prof
    comb.loc[~np.isfinite(comb["prof"]), "prof"] = np.nan

    lag = comb[["GVKEY", "fyear", "prof", "branch"]].copy()
    lag["fyear"] = lag["fyear"] + 5
    lag = lag.rename(columns={"prof": "prof_l", "branch": "branch_l"})
    comb = comb.merge(lag, on=["GVKEY", "fyear"], how="left")
    val = comb["prof"] - comb["prof_l"]
    val = val.where((comb["branch"] == comb["branch_l"]) & (comb["branch"] >= 0))
    comb["val"] = val

    # ---------- eligibility expansion ----------
    comb["avail"] = comb["dd"].dt.to_period("M") + 6
    rec = comb[["GVKEY", "fyear", "avail", "val"]].copy()
    parts = []
    for k in range(12):
        t = rec.copy()
        t["pm"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex["av"] = ex["avail"].astype("int64")
    ex = ex.sort_values(["GVKEY", "pm", "av", "fyear"])
    ex = ex.drop_duplicates(["GVKEY", "pm"], keep="last")
    ex = ex[["GVKEY", "pm", "val"]]

    # ---------- link panel ----------
    lp = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lp["cusip"] = lp["cusip"].astype(str).str.strip().str.upper()
    lp["pm"] = lp["date"].dt.to_period("M")
    lp["GVKEY"] = lp["gvkey"].astype("Int64")
    out = lp.merge(ex.assign(GVKEY=ex["GVKEY"].astype("Int64")), on=["GVKEY", "pm"], how="left")
    out["date"] = out["pm"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
    out["value"] = out["val"].astype("float64")
    res = out[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"], keep="first")
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
