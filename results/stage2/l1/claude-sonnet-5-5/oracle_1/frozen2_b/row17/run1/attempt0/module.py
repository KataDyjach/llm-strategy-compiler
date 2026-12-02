import numpy as np
import pandas as pd

IN = "/inputs/"


def load_family(fname, cols):
    df = pd.read_parquet(IN + fname, columns=cols)
    df["datadate"] = pd.to_datetime(df["datadate"], errors="coerce")
    df = df.dropna(subset=["datadate", "fyearq", "fqtr"])
    df["_nocogs"] = df["cogsq"].isna().astype(int)
    df = df.sort_values("_nocogs", kind="stable")  # stable: file order within priority
    g = df.groupby(["GVKEY", "datadate"], sort=False).first().reset_index()
    return g.drop(columns=["_nocogs", "cogsq"])


def build_records():
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq", "cogsq"]
    main = load_family("ccm_quarterly.parquet", cols)
    d1 = load_family("ccm_quarterly_d1.parquet", cols)
    d1keys = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1keys)]
    q = pd.concat([main, d1], ignore_index=True)
    q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
    return q


def per_gvkey(g):
    g = g.sort_values(["idx", "datadate"], kind="stable")
    idx = g["idx"].to_numpy(dtype=np.int64)
    step = np.maximum(1, np.diff(idx, prepend=idx[0]))
    step[0] = 0
    pos = np.cumsum(step)
    n = pos[-1] + 1
    ratio = np.full(n, np.nan)
    ratio[pos] = g["ratio"].to_numpy()
    sd = pd.Series(ratio).rolling(80, min_periods=10).std(ddof=1)
    vol = sd.shift(1).rolling(4, min_periods=4).mean()
    out = g[["GVKEY", "um"]].copy()
    out["pos"] = pos
    out["vol"] = vol.to_numpy()[pos]
    return out


def main():
    q = build_records()
    q["idx"] = 4 * q["fyearq"].astype(np.int64) + q["fqtr"].astype(np.int64)
    atq = q["atq"].where(q["atq"] != 0)
    q["ratio"] = q["saleq"] / atq
    q.loc[~np.isfinite(q["ratio"]), "ratio"] = np.nan

    dd = q["datadate"]
    ok = q["rdq"].notna() & (q["rdq"] >= dd)
    um_rdq = q["rdq"].dt.year * 12 + q["rdq"].dt.month - 1
    um_def = dd.dt.year * 12 + dd.dt.month - 1 + 4
    q["um"] = np.where(ok, um_rdq, um_def).astype(np.int64)

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["gvkey"] = link["gvkey"].astype("Int64")
    gset = set(link["gvkey"].dropna().astype(np.int64).unique())
    q = q[q["GVKEY"].isin(gset)]

    parts = [per_gvkey(g) for _, g in q.groupby("GVKEY", sort=False)]
    R = pd.concat(parts, ignore_index=True)
    R = R.sort_values(["GVKEY", "um", "pos"], kind="stable")
    R["cmax"] = R.groupby("GVKEY")["pos"].cummax()
    info = R[["GVKEY", "pos", "um", "vol"]].rename(
        columns={"pos": "cmax", "um": "um_sel", "vol": "vol_sel"})
    R = R[["GVKEY", "um", "cmax"]].merge(info, on=["GVKEY", "cmax"], how="left")
    # last record per (GVKEY, um) holds the running max
    R = R.drop_duplicates(["GVKEY", "um"], keep="last")
    R = R.sort_values("um", kind="stable")

    link["month"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype(np.int64)
    link["rowid"] = np.arange(len(link))
    valid = link[link["gvkey"].notna()].copy()
    valid["GVKEY"] = valid["gvkey"].astype(np.int64)
    valid = valid.sort_values("month", kind="stable")
    m = pd.merge_asof(valid[["rowid", "GVKEY", "month"]], R[["GVKEY", "um", "um_sel", "vol_sel"]],
                      left_on="month", right_on="um", by="GVKEY", direction="backward")
    good = m["um_sel"].notna() & (m["month"] <= m["um_sel"] + 5)
    m["value"] = np.where(good, m["vol_sel"], np.nan)

    val = np.full(len(link), np.nan)
    val[m["rowid"].to_numpy()] = m["value"].to_numpy()
    out = pd.DataFrame({
        "cusip": link["cusip"].astype(str).to_numpy(),
        "date": (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]").to_numpy(),
        "value": val.astype(np.float64),
    })
    out = out.drop_duplicates(["cusip", "date"], keep="first")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
