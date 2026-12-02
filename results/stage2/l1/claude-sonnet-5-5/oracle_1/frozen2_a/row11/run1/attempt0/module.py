import numpy as np
import pandas as pd

IN = "/inputs/"

def ym_from_str(s):
    d = pd.to_datetime(s)
    return d.dt.year * 12 + d.dt.month - 1

def load_annual():
    cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
    a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    a["curncd"] = "USD"
    b = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    b["curncd"] = b["curncd"].fillna("CAD")
    df = pd.concat([a, b], ignore_index=True)
    df["datadate"] = pd.to_datetime(df["datadate"])
    # FX conversion to USD
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["datadate"] = pd.to_datetime(fx["datadate"])
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
    p = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="last").sort_index()
    p["cadusd"] = p["USD"] / p["CAD"]
    rate = p["cadusd"].dropna().reset_index().rename(columns={"cadusd": "rate"})
    df = df.sort_values("datadate")
    cad = df["curncd"] == "CAD"
    df["rate"] = 1.0
    if cad.any():
        sub = df.loc[cad, ["datadate"]].copy()
        sub["idx"] = sub.index
        m = pd.merge_asof(sub.sort_values("datadate"), rate.sort_values("datadate"),
                          on="datadate", direction="backward")
        df.loc[m["idx"].values, "rate"] = m["rate"].values
    df["dlc"] = df["dlc"] * df["rate"]
    df["dltt"] = df["dltt"] * df["rate"]
    df["debt"] = df[["dlc", "dltt"]].sum(axis=1, min_count=1)
    # dedupe per gvkey-datadate
    df["nn"] = df["dlc"].notna().astype(int) + df["dltt"].notna().astype(int)
    prim = {"P": 0, "C": 1, "J": 2, "N": 3}
    df["pr"] = df["LINKPRIM"].map(prim).fillna(4)
    df = df.sort_values(["GVKEY", "datadate", "nn", "pr"], ascending=[True, True, False, True])
    df = df.drop_duplicates(["GVKEY", "datadate"], keep="first")
    return df[["GVKEY", "datadate", "debt"]]

def main():
    ann = load_annual()
    ann["ym"] = ann["datadate"].dt.year * 12 + ann["datadate"].dt.month - 1
    parts = []
    for k in range(6, 18):
        t = ann[["GVKEY", "datadate", "debt"]].copy()
        t["obs"] = ann["ym"] + k
        parts.append(t)
    exp = pd.concat(parts, ignore_index=True)
    exp = exp.sort_values(["GVKEY", "obs", "datadate"])
    exp = exp.drop_duplicates(["GVKEY", "obs"], keep="last")
    exp = exp[["GVKEY", "obs", "debt"]]

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["obs"] = d.dt.year * 12 + d.dt.month - 1
    link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    link["GVKEY"] = link["gvkey"].astype("Int64")
    link = link.drop(columns="gvkey")
    exp["GVKEY"] = exp["GVKEY"].astype("Int64")
    out = link.merge(exp, on=["GVKEY", "obs"], how="left")
    out = out.rename(columns={"debt": "value"})
    out["value"] = out["value"].astype("float64")
    out = out[["cusip", "date", "value"]]
    # at most one value per bond-month: prefer non-missing
    out = out.sort_values(["cusip", "date", "value"], na_position="last")
    out = out.drop_duplicates(["cusip", "date"], keep="first")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)

main()
