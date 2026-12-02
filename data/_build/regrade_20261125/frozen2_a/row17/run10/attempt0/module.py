import numpy as np
import pandas as pd

def main():
    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
    link["mend"] = link["date"] + pd.offsets.MonthEnd(0)
    link["gvkey"] = link["gvkey"].astype("Int64")

    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq"]
    q = pd.concat([pd.read_parquet("/inputs/ccm_quarterly.parquet", columns=cols),
                   pd.read_parquet("/inputs/ccm_quarterly_d1.parquet", columns=cols)],
                  ignore_index=True)
    q = q.rename(columns={"GVKEY": "gvkey"})
    q["datadate"] = pd.to_datetime(q["datadate"])
    q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
    gv = set(link["gvkey"].dropna().astype("int64").unique())
    q = q[q["gvkey"].isin(gv)]

    # dedupe: one row per gvkey/datadate, earliest report date first, first non-missing values
    q = q.sort_values(["gvkey", "datadate", "rdq"], na_position="last")
    q = q.groupby(["gvkey", "datadate"], as_index=False).first()
    q["pos"] = q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64")
    q = q.sort_values(["gvkey", "pos", "datadate"]).drop_duplicates(["gvkey", "pos"], keep="last")
    q = q.reset_index(drop=True)

    at = q["atq"].values
    sl = q["saleq"].values
    x = np.where((at > 0) & ~np.isnan(sl), sl / np.where(at > 0, at, 1), np.nan)
    ok = ~np.isnan(x)
    x0 = np.where(ok, x, 0.0)
    g = q["gvkey"].values.astype(np.int64)
    key = g * 100000 + q["pos"].values
    # center per gvkey for numerical stability
    gm = pd.Series(x0).groupby(g).transform("sum") / pd.Series(ok.astype(float)).groupby(g).transform("sum").replace(0, np.nan)
    xc = np.where(ok, x - gm.fillna(0).values, 0.0)
    c1 = np.concatenate([[0], np.cumsum(xc)])
    c2 = np.concatenate([[0], np.cumsum(xc ** 2)])
    cn = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
    start = np.searchsorted(key, key - 79, side="left")
    end = np.arange(len(key)) + 1
    n = cn[end] - cn[start]
    s1 = c1[end] - c1[start]
    s2 = c2[end] - c2[start]
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (s2 - s1 ** 2 / n) / (n - 1)
    var = np.where(n >= 10, np.maximum(var, 0), np.nan)
    q["std"] = np.sqrt(var)

    # usable month index
    dd = q["datadate"]
    dm = dd.dt.year * 12 + dd.dt.month - 1
    rd = q["rdq"]
    rm = rd.dt.year * 12 + rd.dt.month - 1
    use_rdq = rd.notna() & (rd >= dd)
    q["first"] = np.where(use_rdq, rm, dm + 4).astype(np.int64)

    ev = q[["gvkey", "datadate", "first", "std"]].sort_values(["gvkey", "first", "datadate"]).reset_index(drop=True)
    ev["dnum"] = ev["datadate"].astype("int64")
    ev["cm"] = ev.groupby("gvkey")["dnum"].cummax()
    look = ev[["gvkey", "dnum", "first", "std"]].rename(columns={"dnum": "cm", "first": "qfirst", "std": "qstd"})
    ev = ev[["gvkey", "first", "cm"]].merge(look, on=["gvkey", "cm"], how="left")
    ev = ev.sort_values(["first"]).reset_index(drop=True)

    lk = link.dropna(subset=["gvkey"]).copy()
    lk["gvkey"] = lk["gvkey"].astype("int64")
    lk["mi"] = (lk["mend"].dt.year * 12 + lk["mend"].dt.month - 1).astype("int64")
    lk = lk.sort_values("mi")
    m = pd.merge_asof(lk, ev, left_on="mi", right_on="first", by="gvkey", direction="backward")
    valid = (m["mi"] - m["qfirst"]) < 6
    m["value"] = np.where(valid, m["qstd"], np.nan)
    res = m[["cusip", "mend", "value"]].rename(columns={"mend": "date"})

    base = link[["cusip", "mend"]].rename(columns={"mend": "date"})
    out = base.merge(res, on=["cusip", "date"], how="left")
    out = out.drop_duplicates(["cusip", "date"])
    out["value"] = out["value"].astype("float64")
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)

main()
