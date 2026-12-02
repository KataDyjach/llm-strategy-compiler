import numpy as np
import pandas as pd

IN = "/inputs/"


def mkey(s):
    s = pd.to_datetime(s, errors="coerce")
    return (s.dt.year * 12 + s.dt.month - 1)


def clean_annual(df, cad):
    df = df.copy()
    df["datadate"] = pd.to_datetime(df["datadate"], errors="coerce")
    df = df[df["datadate"].notna()]
    ld = pd.to_datetime(df["LINKDT"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    le = df["LINKENDDT"].astype(str)
    le = pd.to_datetime(le.where(le != "E", "2262-01-01"), errors="coerce").fillna(pd.Timestamp("2262-01-01"))
    valid = (ld <= df["datadate"]) & (df["datadate"] <= le)
    df["_v"] = (~valid).astype(int)
    df["_p"] = df["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
    df = df.sort_values(["GVKEY", "datadate", "_v", "_p"], kind="mergesort")
    cols = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]
    g = df.groupby(["GVKEY", "datadate"], sort=False)[cols].first().reset_index()
    if cad:
        fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
        fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
        fx["m"] = mkey(fx["datadate"])
        p = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="first").sort_index()
        r = (p["USD"] / p["CAD"]).ffill()
        g["m"] = mkey(g["datadate"])
        rate = g["m"].map(r)
        rate = rate.fillna(r.dropna().iloc[-1] if r.notna().any() else np.nan)
        for c in cols:
            g[c] = g[c] * rate
        g = g.drop(columns="m")
    return g


def main():
    a = clean_annual(pd.read_parquet(IN + "ccm_annual.parquet",
                     columns=["GVKEY", "LINKPRIM", "LINKDT", "LINKENDDT", "datadate",
                              "che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]), False)
    d = clean_annual(pd.read_parquet(IN + "ccm_annual_d1.parquet",
                     columns=["GVKEY", "LINKPRIM", "LINKDT", "LINKENDDT", "datadate",
                              "che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]), True)
    acc = pd.concat([a, d], ignore_index=True)
    acc = acc.sort_values(["GVKEY", "datadate"], kind="mergesort")
    acc = acc.groupby(["GVKEY", "datadate"], sort=False).first().reset_index()

    debt_missing = acc["dlc"].isna() & acc["dltt"].isna()
    debt = acc["dlc"].fillna(0) + acc["dltt"].fillna(0)
    debt = debt.where(~debt_missing)
    pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0)
    nonE = debt + acc["mib"].fillna(0) + pref - acc["che"] - acc["invt"].fillna(0)
    acc["nonE"] = nonE
    acc["u"] = mkey(acc["datadate"]) + 6
    acc = acc[acc["nonE"].notna()][["GVKEY", "u", "nonE"]]
    acc = acc.sort_values(["u", "GVKEY"]).rename(columns={"GVKEY": "gvkey"})

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["m"] = mkey(link["date"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = mkey(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"])
    df = link.merge(eq[["cusip", "m", "mcap"]], on=["cusip", "m"], how="left")
    df = df.drop_duplicates(["cusip", "m"]).reset_index(drop=True)

    # company equity value: aggregate distinct permnos within permco
    pp = df[df["permco"].notna() & df["permno"].notna() & df["mcap"].notna()]
    pp = pp.groupby(["permco", "m", "permno"], as_index=False)["mcap"].mean()
    gg = pp.groupby(["permco", "m"])["mcap"]
    comp = pd.DataFrame({"s": gg.sum(), "mx": gg.max(), "mn": gg.min()}).reset_index()
    comp["cmcap"] = np.where(np.isclose(comp["mx"], comp["mn"]), comp["mx"], comp["s"])
    df = df.merge(comp[["permco", "m", "cmcap"]], on=["permco", "m"], how="left")
    df["E"] = df["cmcap"].where(df["permco"].notna(), df["mcap"]).fillna(df["mcap"]) / 1000.0
    df.loc[~(df["E"] > 0), "E"] = np.nan

    # accounting match
    keys = df[["gvkey", "m"]].dropna().drop_duplicates()
    keys["gvkey"] = keys["gvkey"].astype("int64")
    keys = keys.sort_values("m")
    mm = pd.merge_asof(keys, acc.assign(u2=acc["u"]), left_on="m", right_on="u",
                       by="gvkey", direction="backward")
    mm.loc[mm["m"] > mm["u2"] + 11, "nonE"] = np.nan
    mm = mm[["gvkey", "m", "nonE"]]
    df["gvkey"] = df["gvkey"].astype("Int64")
    mm["gvkey"] = mm["gvkey"].astype("Int64")
    df = df.merge(mm, on=["gvkey", "m"], how="left")

    df["value"] = ((df["E"] + df["nonE"]) / df["E"]).astype("float64")
    df["value"] = df["value"].replace([np.inf, -np.inf], np.nan)
    y = df["m"] // 12
    mo = df["m"] % 12 + 1
    df["date"] = (pd.to_datetime(dict(year=y, month=mo, day=1)) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    out = df[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
