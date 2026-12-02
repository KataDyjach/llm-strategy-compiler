import numpy as np
import pandas as pd

IN = "/inputs/"

def mi(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")

def combine(df, d1):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    if d1:
        df["curncd"] = df["curncd"].astype("object")
        g = df.groupby(["GVKEY", "fyear"], sort=False)
        out = g[["dlc", "dltt", "curncd"]].first()
    else:
        g = df.groupby(["GVKEY", "fyear"], sort=False)
        out = g[["dlc", "dltt"]].first()
        out["curncd"] = "USD"
    out["dd"] = g["_dd"].max()
    out = out.reset_index()
    out["curncd"] = out["curncd"].fillna("CAD") if d1 else out["curncd"]
    return out

def main():
    # annual records
    ma = pd.read_parquet(IN + "ccm_annual.parquet",
                         columns=["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"])
    da = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                         columns=["GVKEY", "datadate", "fyear", "curncd", "cogs", "xt", "dlc", "dltt"])
    d1keys = set(da["GVKEY"].unique())
    ma = ma[~ma["GVKEY"].isin(d1keys)]
    rec = pd.concat([combine(ma, False), combine(da, True)], ignore_index=True)
    rec["curncd"] = rec["curncd"].astype("object").str.strip().str.upper()

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["m"] = mi(fx["datadate"])
    fx["tocurm"] = fx["tocurm"].str.strip().str.upper()
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack()
    rec["m"] = mi(rec["dd"].dt.strftime("%Y-%m-%d"))
    usd = fx["USD"] if "USD" in fx.columns else pd.Series(dtype=float)
    rate = np.full(len(rec), np.nan)
    isusd = (rec["curncd"] == "USD").values
    rate[isusd] = 1.0
    for c in rec.loc[~isusd, "curncd"].dropna().unique():
        sel = ((rec["curncd"] == c)).values
        if c in fx.columns:
            r = usd / fx[c]
            rate[sel] = rec.loc[sel, "m"].map(r).values
    rec["fx"] = rate

    both = rec[["dlc", "dltt"]]
    s = both.sum(axis=1, min_count=1)
    rec["debt"] = s * rec["fx"]
    rec["avail"] = rec["m"] + 6
    rec = rec.sort_values(["GVKEY", "avail", "fyear"], kind="mergesort")
    rec = rec.drop_duplicates(["GVKEY", "avail"], keep="last")
    rec = rec[["GVKEY", "avail", "debt"]].copy()

    # link
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = mi(lk["date"])
    lk = lk.drop_duplicates(["cusip", "m"]).reset_index(drop=True)
    lk["g"] = lk["gvkey"].astype("float64")
    lk["idx"] = np.arange(len(lk))

    left = lk[lk["g"].notna()].copy()
    left["g"] = left["g"].astype("int64")
    left = left.sort_values("m")
    right = rec.rename(columns={"GVKEY": "g"}).sort_values("avail")
    mg = pd.merge_asof(left, right, left_on="m", right_on="avail", by="g", direction="backward")
    ok = mg["avail"].notna() & (mg["m"] < mg["avail"] + 12)
    mg["value"] = np.where(ok, mg["debt"], np.nan)
    val = np.full(len(lk), np.nan)
    val[mg["idx"].values] = mg["value"].values

    dates = (lk["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    out = pd.DataFrame({"cusip": lk["cusip"].astype(str), "date": dates,
                        "value": val.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)

main()
