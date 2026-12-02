import numpy as np
import pandas as pd
import os


def mon(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def load_q(path, d1):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "niq"]
    if d1:
        cols = cols + ["curncdq"]
    df = pd.read_parquet(path, columns=cols)
    df["ord"] = np.arange(len(df))
    df["datadate"] = pd.to_datetime(df["datadate"], errors="coerce")
    df["rdq"] = pd.to_datetime(df["rdq"], errors="coerce")
    df = df.dropna(subset=["datadate", "fyearq", "fqtr"])
    if d1:
        df["cur"] = df["curncdq"].fillna("CAD")
    else:
        df["cur"] = "USD"
    df["pri"] = df["cogsq"].isna().astype(int)
    df = df.sort_values(["pri", "ord"], kind="stable")
    first_rec = df.drop_duplicates(["GVKEY", "datadate"])[["GVKEY", "datadate", "fyearq", "fqtr"]]
    g = df.groupby(["GVKEY", "datadate"], sort=False)[["rdq", "niq", "cur"]].first().reset_index()
    out = first_rec.merge(g, on=["GVKEY", "datadate"], how="left")
    return out


def main():
    inp = "/inputs/"
    qm = load_q(inp + "ccm_quarterly.parquet", False)
    qd = load_q(inp + "ccm_quarterly_d1.parquet", True)
    d1set = set(qd["GVKEY"].unique())
    qm = qm[~qm["GVKEY"].isin(d1set)]
    Q = pd.concat([qm, qd], ignore_index=True)
    Q = Q.rename(columns={"GVKEY": "gvkey"})
    Q["gvkey"] = Q["gvkey"].astype("int64")
    Q["idx"] = 4 * Q["fyearq"].astype("int64") + Q["fqtr"].astype("int64")
    Q["dmon"] = mon(Q["datadate"])
    ok = Q["rdq"].notna() & (Q["rdq"] >= Q["datadate"])
    rm = mon(Q["rdq"].fillna(Q["datadate"]))
    Q["um"] = np.where(ok, rm, Q["dmon"] + 4).astype("int64")
    Q["dday"] = ((Q["datadate"] - pd.Timestamp("1900-01-01")).dt.days).astype("int64")
    Q["key"] = Q["idx"] * 100000 + Q["dday"]

    # positions
    Q = Q.sort_values(["gvkey", "idx", "dday"]).reset_index(drop=True)
    i = Q.groupby("gvkey").cumcount()
    dense = Q.groupby("gvkey")["idx"].transform(lambda s: (s != s.shift()).cumsum()) - 1
    Q["pos"] = Q["idx"] + (i - dense)
    s4 = Q[["gvkey", "pos"]].copy()
    tot = np.zeros(len(Q))
    for k in range(4):
        r = Q[["gvkey", "pos", "niq"]].copy()
        r["pos"] = r["pos"] + k
        r = r.rename(columns={"niq": "n%d" % k})
        s4 = s4.merge(r, on=["gvkey", "pos"], how="left")
    Q["sum4"] = s4[["n0", "n1", "n2", "n3"]].sum(axis=1, skipna=False).values

    # FX
    fx = pd.read_parquet(inp + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["datadate"] = pd.to_datetime(fx["datadate"], errors="coerce")
    fx = fx.dropna(subset=["datadate", "exratm"])
    fx["m"] = mon(fx["datadate"])
    fx = fx.drop_duplicates(["m", "tocurm"], keep="first")
    usd = fx[fx["tocurm"] == "USD"][["m", "exratm"]].rename(columns={"exratm": "eu"})
    oth = fx[["m", "tocurm", "exratm"]].rename(columns={"tocurm": "cur", "exratm": "ec"})
    Q = Q.merge(usd, left_on="dmon", right_on="m", how="left").drop(columns="m")
    Q = Q.merge(oth, left_on=["dmon", "cur"], right_on=["m", "cur"], how="left").drop(columns="m")
    Q["fx"] = np.where(Q["cur"] == "USD", 1.0, Q["eu"] / Q["ec"])
    Q["val"] = Q["sum4"] * Q["fx"]

    # newest usable by key
    Qs = Q.sort_values(["gvkey", "um"], kind="stable")[["gvkey", "um", "key"]].copy()
    Qs["bk"] = Qs.groupby("gvkey")["key"].cummax()
    Qu = Qs.groupby(["gvkey", "um"], as_index=False)["bk"].max()
    Qu = Qu.sort_values(["um", "gvkey"]).reset_index(drop=True)
    lk = Q[["gvkey", "key", "um", "val"]].rename(columns={"key": "bk", "um": "um_sel"})

    # link / equity panel
    link = pd.read_parquet(inp + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["ck"] = link["cusip"].astype(str).str.strip().str.upper()
    link["mo"] = mon(link["date"])
    eq = pd.read_parquet(inp + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["ck"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["mo"] = mon(eq["date"])
    eq = eq.drop_duplicates(["ck", "mo"])[["ck", "mo", "mcap"]]
    link = link.drop_duplicates(["ck", "mo"])
    p = link.merge(eq, on=["ck", "mo"], how="left")
    p["date_out"] = (p["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")

    pairs = p.loc[p["gvkey"].notna(), ["gvkey", "mo"]].drop_duplicates()
    pairs["gvkey"] = pairs["gvkey"].astype("int64")
    pairs = pairs.sort_values(["mo", "gvkey"]).reset_index(drop=True)
    m = pd.merge_asof(pairs, Qu, left_on="mo", right_on="um", by="gvkey", direction="backward")
    m = m.merge(lk, on=["gvkey", "bk"], how="left")
    valid = m["bk"].notna() & (m["mo"] <= m["um_sel"] + 5)
    m["val"] = np.where(valid, m["val"], np.nan)
    m = m[["gvkey", "mo", "val"]]

    p["gk"] = p["gvkey"].astype("float64")
    m["gk"] = m["gvkey"].astype("float64")
    p = p.merge(m[["gk", "mo", "val"]], on=["gk", "mo"], how="left")
    mc = p["mcap"].astype("float64")
    denom = mc / 1000.0
    v = p["val"] / denom.where(mc.notna() & (mc != 0))
    v = v.replace([np.inf, -np.inf], np.nan)
    res = pd.DataFrame({
        "cusip": p["cusip"].astype(str),
        "date": p["date_out"],
        "value": v.astype("float64"),
    })
    res = res.drop_duplicates(["cusip", "date"])
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
