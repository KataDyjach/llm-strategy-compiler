import numpy as np
import pandas as pd

IN = "/inputs/"
VALS = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]


def load_annual():
    cols = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT", "datadate", "fyear"] + VALS
    main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
    links = pd.concat([main[["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]],
                       d1[["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]]], ignore_index=True)
    d1set = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1set)]
    df = pd.concat([main, d1], ignore_index=True)
    df["ord"] = np.arange(len(df))
    df = df[["GVKEY", "fyear", "datadate", "ord"] + VALS]
    return df, links


def combine(df):
    p = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.assign(p=p)
    df = df.sort_values(["GVKEY", "fyear", "p", "datadate", "ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    comb = g[VALS].first()
    comb["datadate"] = g["datadate"].max()
    return comb.reset_index()


def load_bank():
    main = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
    d1 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
    d1set = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1set)]
    b = pd.concat([main, d1], ignore_index=True)
    b = b[b["tcoe"].notna()]
    b = b.drop_duplicates(["GVKEY", "fyear"], keep="first")
    return b


def main():
    ann, links = load_annual()
    rec = combine(ann)
    rec["datadate"] = pd.to_datetime(rec["datadate"])
    bank = load_bank()
    rec = rec.merge(bank, on=["GVKEY", "fyear"], how="left")
    rec["is_bank"] = rec["tcoe"].notna()

    # CRSP fallback for industry
    need = rec[(~rec["is_bank"]) & rec["sich"].isna()][["GVKEY", "fyear", "datadate"]].copy()
    rec["siccd"] = np.nan
    if len(need):
        lk = links.copy()
        lk["LINKDT"] = lk["LINKDT"].fillna("0000-00-00")
        lk["LINKENDDT"] = lk["LINKENDDT"].fillna("E")
        lk = lk.drop_duplicates()
        m = need.reset_index().merge(lk, on="GVKEY", how="inner")
        dd = m["datadate"].dt.strftime("%Y-%m-%d")
        endv = m["LINKENDDT"].where(m["LINKENDDT"] != "E", "9999-12-31")
        m = m[(m["LINKDT"] <= dd) & (dd <= endv)].copy()
        m["pr"] = np.where(m["LINKPRIM"] == "P", 0, np.where(m["LINKPRIM"] == "C", 1, 2))
        m = m.sort_values(["index", "pr", "LPERMNO"]).drop_duplicates("index")
        crsp = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
        crsp = crsp[crsp["SICCD"] > 0]
        crsp["ym"] = pd.to_datetime(crsp["MthCalDt"]).dt.year * 12 + pd.to_datetime(crsp["MthCalDt"]).dt.month
        crsp = crsp.drop_duplicates(["PERMNO", "ym"], keep="first")[["PERMNO", "ym", "SICCD"]]
        m["ym"] = m["datadate"].dt.year * 12 + m["datadate"].dt.month
        m = m.merge(crsp, left_on=["LPERMNO", "ym"], right_on=["PERMNO", "ym"], how="inner")
        rec.loc[m["index"].values, "siccd"] = m["SICCD"].values

    sic = rec["sich"].where(rec["sich"].notna(), rec["siccd"])
    fin_sic = (sic >= 6000) & (sic <= 6799)
    industry_known = rec["is_bank"] | sic.notna()
    fin = rec["is_bank"] | fin_sic

    pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
    be = (rec["seq"] - pref)
    be = be.where(rec["seq"].notna(), rec["ceq"])
    be = be.where(rec["seq"].notna() | rec["ceq"].notna(), rec["at"] - rec["lt"] - pref)
    num_bank = rec["revt"] - rec["tcoe"] + rec["dp"]
    num_oth = rec["revt"] - rec["xt"] + rec["dp"]
    num_fin = np.where(rec["is_bank"], num_bank, num_oth)
    val_fin = pd.Series(num_fin, index=rec.index) / be.where(be > 0)
    at = rec["at"]
    val_nf = (rec["revt"] - rec["cogs"]) / at.where(at.notna() & (at != 0))
    val = np.where(fin, val_fin, val_nf)
    val = pd.Series(val, index=rec.index).where(industry_known)
    val = val.replace([np.inf, -np.inf], np.nan)
    rec["value"] = val

    rec["m0"] = rec["datadate"].dt.year * 12 + rec["datadate"].dt.month + 6
    r = rec[["GVKEY", "fyear", "m0", "value"]].sort_values(["GVKEY", "m0", "fyear"])
    r = r.drop_duplicates(["GVKEY", "m0"], keep="last")
    r = r.rename(columns={"value": "val"})
    r = r.sort_values("m0")

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"])
    link["midx"] = link["date"].dt.year * 12 + link["date"].dt.month
    link = link.drop_duplicates(["cusip", "midx"], keep="first").reset_index(drop=True)
    link["gvkey"] = link["gvkey"].astype("Int64")

    pairs = link.loc[link["gvkey"].notna(), ["gvkey", "midx"]].drop_duplicates()
    pairs["gvkey"] = pairs["gvkey"].astype("int64")
    pairs = pairs.sort_values("midx")
    mm = pd.merge_asof(pairs, r.rename(columns={"GVKEY": "gvkey"}), left_on="midx", right_on="m0",
                       by="gvkey", direction="backward")
    mm["val"] = mm["val"].where(mm["midx"] <= mm["m0"] + 11)
    mm = mm[["gvkey", "midx", "val"]]

    link["gk"] = link["gvkey"].astype("float64")
    mm["gk"] = mm["gvkey"].astype("float64")
    out = link.merge(mm[["gk", "midx", "val"]], on=["gk", "midx"], how="left")
    out["date"] = (out["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    res = pd.DataFrame({"cusip": out["cusip"].astype(str),
                        "date": out["date"],
                        "value": out["val"].astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
