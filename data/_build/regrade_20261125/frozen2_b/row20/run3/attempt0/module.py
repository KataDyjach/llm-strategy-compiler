import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

ITEMS = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]


def load_annual(fname, cur):
    cols = ["GVKEY", "datadate", "fyear"] + ITEMS
    df = pd.read_parquet(IN + fname, columns=cols)
    df["_ord"] = np.arange(len(df))
    df["datadate"] = pd.to_datetime(df["datadate"])
    df["cur"] = cur
    return df


def combine(df):
    df = df.copy()
    pr = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_pr"] = pr
    df = df.sort_values(["GVKEY", "fyear", "_pr", "datadate", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[ITEMS].first()
    comb["datadate"] = g["datadate"].max()
    comb["cur"] = g["cur"].first()
    return comb.reset_index()


def main():
    # ---------- annual family ----------
    a_main = load_annual("ccm_annual.parquet", "USD")
    a_d1 = load_annual("ccm_annual_d1.parquet", "CAD")
    d1_g = set(a_d1["GVKEY"].unique())
    a_main = a_main[~a_main["GVKEY"].isin(d1_g)]
    ann = pd.concat([a_main, a_d1], ignore_index=True)
    comb = combine(ann)

    # link records for CRSP fallback
    lk_cols = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]
    lk = pd.concat([pd.read_parquet(IN + "ccm_annual.parquet", columns=lk_cols),
                    pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=lk_cols)],
                   ignore_index=True).drop_duplicates()
    lk["ldt"] = pd.to_datetime(lk["LINKDT"], errors="coerce")
    lk["ledt"] = pd.to_datetime(lk["LINKENDDT"], errors="coerce")  # 'E' -> NaT
    lk["rank"] = np.where(lk["LINKPRIM"] == "P", 0, np.where(lk["LINKPRIM"] == "C", 1, 2))

    # ---------- bank family ----------
    b_main = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "datadate", "tcoe"])
    b_main["cur"] = "USD"
    b_d1 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "datadate", "tcoe", "curcd"])
    b_d1 = b_d1.rename(columns={"curcd": "cur"})
    bd1_g = set(b_d1["GVKEY"].unique())
    b_main = b_main[~b_main["GVKEY"].isin(bd1_g)]
    bank = pd.concat([b_main, b_d1], ignore_index=True)
    bank = bank[bank["tcoe"].notna()]
    bank["datadate"] = pd.to_datetime(bank["datadate"])
    bank = bank.drop_duplicates(["GVKEY", "fyear"], keep="first")
    bank = bank.rename(columns={"tcoe": "tcoe_b", "cur": "bcur", "datadate": "bdate"})

    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["ym"] = pd.to_datetime(fx["datadate"]).dt.year * 12 + pd.to_datetime(fx["datadate"]).dt.month - 1
    fx = fx.drop_duplicates(["ym", "tocurm"])
    fxd = {(r, c): e for r, c, e in zip(fx["ym"], fx["tocurm"], fx["exratm"])}

    comb = comb.merge(bank[["GVKEY", "fyear", "tcoe_b", "bcur", "bdate"]], on=["GVKEY", "fyear"], how="left")
    # currency conversion of tcoe to annual record currency
    tcoe = comb["tcoe_b"].values.copy()
    mism = comb["tcoe_b"].notna() & (comb["bcur"] != comb["cur"])
    if mism.any():
        idx = np.where(mism.values)[0]
        for i in idx:
            ym = comb["bdate"].iloc[i].year * 12 + comb["bdate"].iloc[i].month - 1
            ea = fxd.get((ym, comb["cur"].iloc[i]), np.nan) if comb["cur"].iloc[i] != "GBP" else 1.0
            eb = fxd.get((ym, comb["bcur"].iloc[i]), np.nan) if comb["bcur"].iloc[i] != "GBP" else 1.0
            tcoe[i] = tcoe[i] * ea / eb
    comb["tcoe"] = tcoe
    is_bank = comb["tcoe_b"].notna().values

    # ---------- industry ----------
    sic = comb["sich"].where(comb["sich"] > 0)
    need = sic.isna().values & ~is_bank
    if need.any():
        sub = comb.loc[need, ["GVKEY", "fyear", "datadate"]].reset_index().rename(columns={"index": "ci"})
        m = sub.merge(lk[["GVKEY", "LPERMNO", "ldt", "ledt", "rank"]], on="GVKEY", how="inner")
        ok = ((m["ldt"].isna()) | (m["ldt"] <= m["datadate"])) & ((m["ledt"].isna()) | (m["datadate"] <= m["ledt"]))
        m = m[ok].sort_values(["ci", "rank", "LPERMNO"]).drop_duplicates("ci")
        cr = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "SICCD"])
        d = pd.to_datetime(cr["MthCalDt"])
        cr["ym"] = d.dt.year * 12 + d.dt.month - 1
        cr = cr[cr["SICCD"] > 0].drop_duplicates(["PERMNO", "ym"], keep="first")
        m["ym"] = m["datadate"].dt.year * 12 + m["datadate"].dt.month - 1
        m = m.merge(cr[["PERMNO", "ym", "SICCD"]], left_on=["LPERMNO", "ym"], right_on=["PERMNO", "ym"], how="left")
        s2 = pd.Series(np.nan, index=comb.index)
        s2.loc[m["ci"].values] = m["SICCD"].values
        sic = sic.fillna(s2)
    sic = sic.values
    sic_ok = ~np.isnan(sic)
    is_fin = sic_ok & (sic >= 6000) & (sic <= 6799)

    # ---------- profitability ----------
    pref = comb["pstkrv"].fillna(comb["pstkl"]).fillna(comb["pstk"]).fillna(0.0)
    be = (comb["seq"] - pref)
    be = be.where(comb["seq"].notna(), comb["ceq"])
    be = be.where(be.notna(), comb["at"] - comb["lt"] - pref)
    be = be.where(comb["seq"].notna() | comb["ceq"].notna() | (comb["at"].notna() & comb["lt"].notna()))
    be_ok = be > 0

    nf = (comb["revt"] - comb["cogs"]) / comb["at"].where(comb["at"] != 0)
    fb = (comb["revt"] - comb["tcoe"] + comb["dp"]) / be.where(be_ok)
    fo = (comb["revt"] - comb["xt"] + comb["dp"]) / be.where(be_ok)
    val = np.full(len(comb), np.nan)
    nfv = nf.values
    fbv = fb.values
    fov = fo.values
    val = np.where(is_bank, fbv, np.where(~sic_ok, np.nan, np.where(is_fin, fov, nfv)))
    val = np.where(np.isinf(val), np.nan, val)
    comb["val"] = val

    # ---------- availability expansion ----------
    ym_end = comb["datadate"].dt.year * 12 + comb["datadate"].dt.month - 1
    comb["avail"] = ym_end + 6
    rec = comb[["GVKEY", "fyear", "avail", "val"]]
    parts = []
    for k in range(12):
        t = rec.copy()
        t["ym"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "ym", "avail", "fyear"], ascending=[True, True, False, False])
    ex = ex.drop_duplicates(["GVKEY", "ym"], keep="first")[["GVKEY", "ym", "val"]]

    # ---------- bond panel ----------
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["ym"] = d.dt.year * 12 + d.dt.month - 1
    link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    link["GVKEY"] = link["gvkey"].astype("Int64")
    link = link.drop_duplicates(["cusip", "date"], keep="first")
    has = link["GVKEY"].notna()
    l1 = link[has].copy()
    l1["GVKEY"] = l1["GVKEY"].astype("int64")
    l1 = l1.merge(ex, on=["GVKEY", "ym"], how="left")
    res = link[["cusip", "date"]].copy()
    res["value"] = np.nan
    res.loc[l1.index if False else link.index[has], "value"] = l1["val"].values
    res["value"] = res["value"].astype("float64")
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet(OUT, index=False)


main()
