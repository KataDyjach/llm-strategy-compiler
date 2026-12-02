import numpy as np
import pandas as pd

IN = "/inputs/"


def mord(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def prep_quarterly(df, d1):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["datadate"] = pd.to_datetime(df["datadate"], errors="coerce")
    df = df.dropna(subset=["datadate", "fyearq", "fqtr"])
    if not d1:
        df["curncdq"] = "USD"
    else:
        df["curncdq"] = df["curncdq"].fillna("CAD")
    df["_pri"] = df["cogsq"].isna().astype(int)
    df = df.sort_values(["_pri", "_ord"], kind="stable")
    g = df.groupby(["GVKEY", "datadate"], sort=False)
    out = g.agg(niq=("niq", "first"), rdq=("rdq", "first"),
                cur=("curncdq", "first"),
                fyearq=("fyearq", lambda x: x.iloc[0]),
                fqtr=("fqtr", lambda x: x.iloc[0])).reset_index()
    return out


def main():
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq", "cogsq"]
    qm = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols)
    qd = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols + ["curncdq"])
    d1set = set(qd["GVKEY"].unique())
    qm = qm[~qm["GVKEY"].isin(d1set)]
    q = pd.concat([prep_quarterly(qm, False), prep_quarterly(qd, True)], ignore_index=True)
    q = q.rename(columns={"GVKEY": "gvkey"})
    q["idx"] = 4 * q["fyearq"].astype("int64") + q["fqtr"].astype("int64")
    q = q.sort_values(["gvkey", "idx", "datadate"], kind="stable").reset_index(drop=True)

    # positions
    prev_idx = q.groupby("gvkey")["idx"].shift(1)
    step = (q["idx"] - prev_idx).clip(lower=1)
    step = step.where(prev_idx.notna(), q["idx"].astype(float))
    q["pos"] = step.groupby(q["gvkey"]).cumsum()

    # 4-quarter sum
    ok = q["niq"].notna()
    ssum = q["niq"].copy()
    for k in (1, 2, 3):
        sg = q["gvkey"].shift(k)
        sp = q["pos"].shift(k)
        sn = q["niq"].shift(k)
        valid = (sg == q["gvkey"]) & (sp == q["pos"] - k) & sn.notna()
        ssum = ssum + sn.where(valid)
        ok = ok & valid
    q["ssum"] = ssum.where(ok)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["datadate"] = pd.to_datetime(fx["datadate"], errors="coerce")
    fx = fx.dropna(subset=["datadate", "exratm"])
    fx["mo"] = mord(fx["datadate"])
    fxf = fx.groupby(["mo", "tocurm"], sort=False)["exratm"].first()
    fxd = fxf.to_dict()
    q["qmo"] = mord(q["datadate"])
    usd = q["qmo"].map(lambda m: fxd.get((m, "USD"), np.nan))
    fxv = np.ones(len(q))
    cur = q["cur"].values
    nonusd = cur != "USD"
    if nonusd.any():
        sub = q.loc[nonusd]
        vals = []
        for m, c in zip(sub["qmo"].values, sub["cur"].values):
            u = fxd.get((m, "USD"), np.nan)
            cc = fxd.get((m, c), np.nan)
            vals.append(u / cc if (cc == cc and cc != 0) else np.nan)
        fxv[nonusd] = vals
    q["fx"] = fxv

    # usable month
    rdq = pd.to_datetime(q["rdq"], errors="coerce")
    use_r = rdq.notna() & (rdq >= q["datadate"])
    m0 = np.where(use_r, mord(rdq.fillna(q["datadate"])), q["qmo"] + 4)
    q["m0"] = m0.astype("int64")
    q["r"] = q.groupby("gvkey").cumcount()
    q["val"] = q["ssum"] * q["fx"]

    # events: newest by rank among usable
    ev = q.groupby(["gvkey", "m0"], as_index=False)["r"].max().sort_values(["gvkey", "m0"])
    ev["rmax"] = ev.groupby("gvkey")["r"].cummax()
    ev = ev[["gvkey", "m0", "rmax"]].sort_values("m0", kind="stable")

    # link & equity
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["key"] = link["cusip"].astype(str).str.strip().str.upper()
    link["mo"] = mord(pd.to_datetime(link["date"]))
    link["date"] = (pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    link = link.drop_duplicates(["key", "mo"], keep="first").reset_index(drop=True)

    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["key"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["mo"] = mord(pd.to_datetime(eq["date"]))
    eq = eq.drop_duplicates(["key", "mo"], keep="first")[["key", "mo", "mcap"]]
    link = link.merge(eq, on=["key", "mo"], how="left")

    pairs = link.loc[link["gvkey"].notna(), ["gvkey", "mo"]].copy()
    pairs["gvkey"] = pairs["gvkey"].astype("int64")
    pairs = pairs.drop_duplicates().sort_values("mo", kind="stable")
    pairs = pd.merge_asof(pairs, ev.rename(columns={"m0": "mo"}), on="mo", by="gvkey",
                          direction="backward")
    rec = q[["gvkey", "r", "m0", "val"]].rename(columns={"r": "rmax"})
    pairs = pairs.merge(rec, on=["gvkey", "rmax"], how="left")
    pairs["val"] = pairs["val"].where((pairs["mo"] - pairs["m0"]) <= 5)
    pairs = pairs[["gvkey", "mo", "val"]]

    link["gv"] = link["gvkey"].astype("Int64")
    link = link.drop(columns=["gvkey"])
    link["gvkey"] = link["gv"]
    lk = link.copy()
    lk["gvkey"] = lk["gvkey"].astype("float64")
    pairs["gvkey"] = pairs["gvkey"].astype("float64")
    lk = lk.merge(pairs, on=["gvkey", "mo"], how="left")
    mc = lk["mcap"].astype(float)
    mc = mc.where(mc != 0)
    lk["value"] = (lk["val"] / (mc / 1000.0)).astype("float64")
    lk["value"] = lk["value"].replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame({"cusip": lk["cusip"].astype(str), "date": lk["date"],
                        "value": lk["value"].astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
