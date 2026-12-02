import numpy as np
import pandas as pd

def combine(df, extra_cols):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["dlc", "dltt"] + extra_cols].first()   # first non-null per item
    out["datadate"] = g["_dd"].max()
    return out.reset_index()

def main():
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
    main_df = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
    d1 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols + ["curncd"])
    main_c = combine(main_df, [])
    main_c["cur"] = "USD"
    d1_c = combine(d1, ["curncd"])
    d1_c["cur"] = d1_c["curncd"].fillna("CAD")
    d1_c = d1_c.drop(columns=["curncd"])
    d1_keys = set(d1_c["GVKEY"].unique())
    main_c = main_c[~main_c["GVKEY"].isin(d1_keys)]
    acc = pd.concat([main_c, d1_c], ignore_index=True)

    # FX
    fx = pd.read_parquet("/inputs/fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["m"] = pd.to_datetime(fx["datadate"]).dt.to_period("M").astype("int64")
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack()
    acc["m_fy"] = acc["datadate"].dt.to_period("M").astype("int64")
    usd_q = fx["USD"].reindex(acc["m_fy"]).to_numpy() if "USD" in fx else np.full(len(acc), np.nan)
    fxrate = np.full(len(acc), np.nan)
    cur = acc["cur"].to_numpy()
    for c in np.unique(cur):
        mask = cur == c
        if c == "USD":
            fxrate[mask] = 1.0
        elif c in fx.columns:
            cq = fx[c].reindex(acc["m_fy"][mask]).to_numpy()
            fxrate[mask] = usd_q[mask] / cq
    acc["fx"] = fxrate
    both = acc[["dlc", "dltt"]]
    debt = both.sum(axis=1, min_count=1)
    acc["debt"] = debt * acc["fx"]

    acc["start"] = acc["m_fy"] + 6
    acc = acc.sort_values(["GVKEY", "start", "fyear"])
    acc = acc.drop_duplicates(["GVKEY", "start"], keep="last")
    acc = acc[["GVKEY", "start", "debt"]].sort_values("start")

    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"])
    link["m"] = link["date"].dt.to_period("M").astype("int64")
    link["out_date"] = (link["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    link = link.drop_duplicates(["cusip", "m"], keep="first").reset_index(drop=True)

    valid = link["gvkey"].notna()
    q = pd.DataFrame({"idx": link.index[valid],
                      "GVKEY": link.loc[valid, "gvkey"].astype("int64").to_numpy(),
                      "m": link.loc[valid, "m"].to_numpy()})
    qu = q[["GVKEY", "m"]].drop_duplicates().sort_values("m")
    mg = pd.merge_asof(qu, acc.rename(columns={"start": "m_s"}),
                       left_on="m", right_on="m_s", by="GVKEY", direction="backward")
    mg.loc[mg["m"] > mg["m_s"] + 11, "debt"] = np.nan
    q = q.merge(mg[["GVKEY", "m", "debt"]], on=["GVKEY", "m"], how="left")
    val = np.full(len(link), np.nan)
    val[q["idx"].to_numpy()] = q["debt"].to_numpy()

    res = pd.DataFrame({"cusip": link["cusip"].astype(str),
                        "date": link["out_date"],
                        "value": val.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)

main()
