import numpy as np
import pandas as pd

IN = "/inputs/"


def mnum(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def load_family(path, is_d1):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "niq"]
    if is_d1:
        cols.append("curncdq")
    df = pd.read_parquet(IN + path, columns=cols)
    df["order"] = np.arange(len(df))
    if not is_d1:
        df["cur"] = "USD"
    else:
        df["cur"] = df["curncdq"].astype("object").str.strip().str.upper()
        df = df.drop(columns=["curncdq"])
    return df


def combine(df):
    df = df.copy()
    df["datadate"] = pd.to_datetime(df["datadate"], errors="coerce")
    df["rdq"] = pd.to_datetime(df["rdq"], errors="coerce")
    df = df[df["datadate"].notna() & df["fyearq"].notna() & df["fqtr"].notna()]
    df["nocogs"] = df["cogsq"].isna().astype(int)
    df = df.sort_values(["nocogs", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "datadate"], sort=False)
    out = g[["fyearq", "fqtr", "rdq", "niq", "cur"]].first().reset_index()
    return out


def main():
    mq = load_family("ccm_quarterly.parquet", False)
    dq = load_family("ccm_quarterly_d1.parquet", True)
    d1keys = set(dq["GVKEY"].unique())
    mq = mq[~mq["GVKEY"].isin(d1keys)]
    dq["cur"] = dq["cur"].fillna("CAD")
    q = pd.concat([combine(mq), combine(dq)], ignore_index=True)
    q = q.rename(columns={"GVKEY": "gvkey"})
    q["gvkey"] = q["gvkey"].astype("int64")
    q["idx"] = (4 * q["fyearq"] + q["fqtr"]).astype("int64")
    q = q.sort_values(["gvkey", "idx", "datadate"]).reset_index(drop=True)

    # positions
    didx = q.groupby("gvkey")["idx"].diff()
    step = np.maximum(1, didx.fillna(0)).astype("int64")
    q["pos"] = step.groupby(q["gvkey"]).cumsum()
    # four-quarter sum
    s = q["niq"].copy()
    base = q[["gvkey", "pos", "niq"]]
    for k in (1, 2, 3):
        sh = base.copy()
        sh["pos"] = sh["pos"] + k
        sh = sh.rename(columns={"niq": "n%d" % k})
        q = q.merge(sh, on=["gvkey", "pos"], how="left")
    q["sum4"] = q[["niq", "n1", "n2", "n3"]].sum(axis=1, skipna=False)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()]
    fx["m"] = fx["datadate"].str[:7]
    fx["tocurm"] = fx["tocurm"].str.strip().str.upper()
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first()
    fxd = fx.to_dict()
    qm = q["datadate"].dt.strftime("%Y-%m")
    fxv = []
    for m, c in zip(qm.values, q["cur"].values):
        if c is None or (isinstance(c, float)):
            fxv.append(np.nan)
        elif c == "USD":
            fxv.append(1.0)
        else:
            u = fxd.get((m, "USD"))
            x = fxd.get((m, c))
            fxv.append(u / x if (u is not None and x is not None and x != 0) else np.nan)
    q["fx"] = fxv

    # usable month
    dm = mnum(q["datadate"])
    ok = q["rdq"].notna() & (q["rdq"] >= q["datadate"])
    rm = mnum(q["rdq"].fillna(q["datadate"]))
    q["um"] = np.where(ok, rm, dm + 4).astype("int64")
    q["key"] = q["idx"].astype("int64") * 100000 + (q["datadate"] - pd.Timestamp("1900-01-01")).dt.days.astype("int64")
    q["val"] = q["sum4"] * q["fx"]
    q = q.sort_values(["gvkey", "um", "key"]).reset_index(drop=True)
    q["cmax"] = q.groupby("gvkey")["key"].cummax()
    recs = q[["gvkey", "key", "um", "val"]].rename(columns={"um": "um_sel", "key": "ksel"})

    # panel
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    eq["cusip"] = eq["cusip"].astype("object").str.strip().str.upper()
    lk["cusip"] = lk["cusip"].astype("object").str.strip().str.upper()
    eq["date"] = eq["date"].astype("datetime64[ns]")
    eq["m"] = mnum(eq["date"])
    lk["m"] = mnum(lk["date"].astype("datetime64[ns]"))
    lk = lk.drop(columns=["date"]).drop_duplicates(["cusip", "m"])
    eq = eq.drop_duplicates(["cusip", "m"])
    p = eq.merge(lk, on=["cusip", "m"], how="left")
    p["gvkey"] = p["gvkey"].astype("Int64")

    pu = p[p["gvkey"].notna()][["gvkey", "m"]].drop_duplicates()
    pu["gvkey"] = pu["gvkey"].astype("int64")
    pu = pu.sort_values("m")
    left = q[["gvkey", "um", "cmax"]].sort_values("um")
    asof = pd.merge_asof(pu, left, left_on="m", right_on="um", by="gvkey", direction="backward")
    asof = asof.merge(recs, left_on=["gvkey", "cmax"], right_on=["gvkey", "ksel"], how="left")
    asof["valid"] = asof["cmax"].notna() & ((asof["m"] - asof["um_sel"]) <= 5)
    asof["val"] = np.where(asof["valid"], asof["val"], np.nan)
    asof = asof[["gvkey", "m", "val"]]

    p["gk"] = p["gvkey"].astype("float64")
    asof["gk"] = asof["gvkey"].astype("float64")
    p = p.merge(asof[["gk", "m", "val"]], on=["gk", "m"], how="left")
    mc = p["mcap"].astype("float64")
    mc = mc.where(mc != 0)
    p["value"] = (p["val"] / (mc / 1000.0)).astype("float64")
    p["value"] = p["value"].replace([np.inf, -np.inf], np.nan)
    out = p[["cusip", "date", "value"]].copy()
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    out["cusip"] = out["cusip"].astype(str)
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
