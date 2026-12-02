import numpy as np
import pandas as pd

IN = "/inputs/"


def mord(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def main():
    # ---------- quarterly data ----------
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"]
    qm = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols)
    qm["cur"] = "USD"
    qd = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols + ["curncdq"])
    qd["cur"] = qd["curncdq"].fillna("CAD")
    qd = qd.drop(columns=["curncdq"])
    q = pd.concat([qm, qd], ignore_index=True)
    q["datadate"] = pd.to_datetime(q["datadate"])
    q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
    q = q.rename(columns={"GVKEY": "gvkey"})
    q["gvkey"] = q["gvkey"].astype("int64")
    # resolve duplicate rows: prefer rows with niq and rdq present
    q["_a"] = q["niq"].isna().astype(int)
    q["_b"] = q["rdq"].isna().astype(int)
    q = q.sort_values(["gvkey", "datadate", "_a", "_b"], kind="mergesort")
    q = q.drop_duplicates(["gvkey", "datadate"], keep="first")

    # fx conversion to USD at quarter-end month
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["m"] = mord(pd.to_datetime(fx["datadate"]))
    fx = fx.drop_duplicates(["m", "tocurm"])
    fxp = fx.pivot(index="m", columns="tocurm", values="exratm")
    q["qm"] = mord(q["datadate"])
    usd = fxp["USD"] if "USD" in fxp else None
    rate = pd.Series(np.nan, index=q.index)
    is_usd = q["cur"] == "USD"
    rate[is_usd] = 1.0
    for cur in q.loc[~is_usd, "cur"].unique():
        if cur in fxp.columns and usd is not None:
            r = (usd / fxp[cur])
            sel = q["cur"] == cur
            rate[sel] = q.loc[sel, "qm"].map(r).values
    q["ni"] = q["niq"] * rate

    q = q[q["fyearq"].notna() & q["fqtr"].notna()].copy()
    q["idx"] = q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64")
    q = q.sort_values(["gvkey", "idx", "datadate"]).drop_duplicates(["gvkey", "idx"], keep="last")

    # four-quarter sum requiring all four consecutive fiscal positions
    base = q[["gvkey", "idx", "ni"]]
    s = q["ni"].copy()
    for k in (1, 2, 3):
        sh = base.copy()
        sh["idx"] = sh["idx"] + k
        sh = sh.rename(columns={"ni": "ni_k"})
        mm = q[["gvkey", "idx"]].merge(sh, on=["gvkey", "idx"], how="left")
        s = s.values + mm["ni_k"].values
        s = pd.Series(s, index=q.index)
    q["ni4"] = s.values

    # usable month
    ok = q["rdq"].notna() & (q["rdq"] >= q["datadate"])
    rm = mord(q["rdq"].fillna(pd.Timestamp("1900-01-01")))
    q["u"] = np.where(ok, rm, q["qm"] + 4)
    q = q[["gvkey", "idx", "u", "ni4"]]

    # per gvkey, usable month: keep newest quarter; running max over usable months
    q = q.sort_values(["gvkey", "u", "idx"]).drop_duplicates(["gvkey", "u"], keep="last")
    q = q.sort_values(["gvkey", "u"]).reset_index(drop=True)
    q["cm"] = q.groupby("gvkey")["idx"].cummax()
    newmax = q["idx"] == q["cm"]
    pos = pd.Series(np.where(newmax, np.arange(len(q)), np.nan))
    pos = pos.groupby(q["gvkey"]).ffill().astype("int64").values
    q["ni4_c"] = q["ni4"].values[pos]
    q["u_c"] = q["u"].values[pos]
    qt = q[["gvkey", "u", "ni4_c", "u_c"]].copy()
    qt = qt.sort_values("u").reset_index(drop=True)

    # ---------- bond panel ----------
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"]) + pd.offsets.MonthEnd(0)
    link = link.drop_duplicates(["cusip", "date"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["date"] = pd.to_datetime(eq["date"]) + pd.offsets.MonthEnd(0)
    eq = eq.drop_duplicates(["cusip", "date"])
    df = link.merge(eq, on=["cusip", "date"], how="left")
    df["m"] = mord(df["date"])
    df["gvkey"] = df["gvkey"].astype("Int64")

    has = df["gvkey"].notna()
    sub = df.loc[has, ["m", "gvkey"]].copy()
    sub["gvkey"] = sub["gvkey"].astype("int64")
    sub["_i"] = sub.index
    sub = sub.sort_values("m")
    mg = pd.merge_asof(sub, qt, left_on="m", right_on="u", by="gvkey", direction="backward")
    mg["ni"] = np.where((mg["m"] - mg["u_c"]) <= 5, mg["ni4_c"], np.nan)
    ni = pd.Series(mg["ni"].values, index=mg["_i"].values)

    df["ni"] = np.nan
    df.loc[ni.index, "ni"] = ni.values
    mcap = df["mcap"].where(df["mcap"] > 0)
    # ni in millions -> thousands of USD to match mcap
    val = df["ni"] * 1000.0 / mcap
    val = val.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame({
        "cusip": df["cusip"].astype(str),
        "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
        "value": val.astype("float64"),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
