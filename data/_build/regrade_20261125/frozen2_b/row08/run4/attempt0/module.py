import pandas as pd
import numpy as np

IN = "/inputs/"


def ym_of(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def combine(path, cols, has_cur):
    df = pd.read_parquet(IN + path, columns=cols)
    df["_ord"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"], errors="coerce")
    df = df[df["dd"].notna() & df["fyearq"].notna() & df["fqtr"].notna()].copy()
    df["_pri"] = np.where(df["cogsq"].notna(), 0, 1)
    df["rdq_d"] = pd.to_datetime(df["rdq"], errors="coerce")
    df = df.sort_values(["GVKEY", "dd", "_pri", "_ord"], kind="mergesort")
    agg = {"fyearq": "first", "fqtr": "first", "niq": "first", "rdq_d": "first"}
    if has_cur:
        agg["curncdq"] = "first"
    g = df.groupby(["GVKEY", "dd"], sort=False).agg(agg).reset_index()
    if not has_cur:
        g["curncdq"] = "USD"
    else:
        g["curncdq"] = g["curncdq"].fillna("CAD")
    return g


def main():
    mainq = combine("ccm_quarterly.parquet",
                    ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "niq"], False)
    d1q = combine("ccm_quarterly_d1.parquet",
                  ["GVKEY", "datadate", "fyearq", "fqtr", "curncdq", "rdq", "cogsq", "niq"], True)
    d1keys = set(d1q["GVKEY"].unique())
    mainq = mainq[~mainq["GVKEY"].isin(d1keys)]
    q = pd.concat([mainq, d1q], ignore_index=True)
    q["GVKEY"] = q["GVKEY"].astype("int64")
    q["idx"] = 4 * q["fyearq"].astype("int64") + q["fqtr"].astype("int64")
    q = q.sort_values(["GVKEY", "idx", "dd"], kind="mergesort").reset_index(drop=True)
    # positions (cascade for shared labels)
    k = q.groupby("GVKEY").cumcount()
    q["_t"] = q["idx"] - k
    q["pos"] = q.groupby("GVKEY")["_t"].cummax() + k
    q["oid"] = np.arange(len(q))

    # four-quarter sum
    s = q[["GVKEY", "pos", "niq"]]
    tot = q["niq"].copy()
    for off in (1, 2, 3):
        sh = s.copy()
        sh["pos"] = sh["pos"] + off
        sh = sh.rename(columns={"niq": "n%d" % off})
        m = q[["GVKEY", "pos"]].merge(sh, on=["GVKEY", "pos"], how="left")
        tot = tot + m["n%d" % off].values
    q["sum4"] = tot

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()]
    fx["ym"] = ym_of(pd.to_datetime(fx["datadate"]))
    fx = fx.groupby(["ym", "tocurm"], sort=False)["exratm"].first().unstack()
    usd = fx["USD"] if "USD" in fx.columns else pd.Series(np.nan, index=fx.index)
    q["qym"] = ym_of(q["dd"])
    fxv = np.full(len(q), np.nan)
    isusd = (q["curncdq"] == "USD").values
    fxv[isusd] = 1.0
    for c in q.loc[~isusd, "curncdq"].unique():
        if c not in fx.columns:
            continue
        rate = (usd / fx[c])
        msk = (q["curncdq"] == c).values
        fxv[msk] = q.loc[msk, "qym"].map(rate).values
    q["fx"] = fxv
    q["val_ni"] = q["sum4"] * q["fx"]

    # first usable month
    dd_ym = q["qym"]
    rd = q["rdq_d"]
    ok = rd.notna() & (rd >= q["dd"])
    rd_ym = ym_of(rd.fillna(pd.Timestamp("1900-01-01")))
    q["m0"] = np.where(ok, rd_ym, dd_ym + 4)
    q = q.sort_values(["GVKEY", "m0", "oid"], kind="mergesort").reset_index(drop=True)
    q["cmax"] = q.groupby("GVKEY")["oid"].cummax()
    byoid = q.set_index("oid")[["val_ni", "m0"]]

    # link & equity
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["ym"] = ym_of(link["date"])
    link = link.drop_duplicates(["cusip", "ym"], keep="first").reset_index(drop=True)
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["ym"] = ym_of(eq["date"])
    eq = eq.drop_duplicates(["cusip", "ym"], keep="first")[["cusip", "ym", "mcap"]]
    link = link.merge(eq, on=["cusip", "ym"], how="left")

    # asof to newest usable quarter
    L = link[link["gvkey"].notna()][["gvkey", "ym"]].copy()
    L["gvkey"] = L["gvkey"].astype("int64")
    L["_i"] = L.index
    qq = q[["GVKEY", "m0", "cmax"]].rename(columns={"GVKEY": "gvkey"})
    qq = qq.sort_values("m0", kind="mergesort")
    L = L.sort_values("ym", kind="mergesort")
    r = pd.merge_asof(L, qq, left_on="ym", right_on="m0", by="gvkey", direction="backward")
    r = r.set_index("_i")
    good = r["cmax"].notna()
    cm = r.loc[good, "cmax"].astype("int64")
    info = byoid.loc[cm.values]
    ni = pd.Series(np.nan, index=r.index)
    m0sel = pd.Series(np.nan, index=r.index)
    ni.loc[good] = info["val_ni"].values
    m0sel.loc[good] = info["m0"].values
    valid = good & (r["ym"] <= m0sel + 5)
    ni = ni.where(valid)

    link["ni"] = np.nan
    link.loc[ni.index, "ni"] = ni.values
    mc = link["mcap"].where(link["mcap"].notna() & (link["mcap"] != 0))
    link["value"] = (link["ni"] / (mc / 1000.0)).astype("float64")
    link["value"] = link["value"].replace([np.inf, -np.inf], np.nan)

    y = link["ym"] // 12
    mth = link["ym"] % 12 + 1
    date = pd.to_datetime(pd.DataFrame({"year": y, "month": mth, "day": 1})) + pd.offsets.MonthEnd(0)
    out = pd.DataFrame({"cusip": link["cusip"].astype(str), "date": date.values.astype("datetime64[ns]"),
                        "value": link["value"].astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
