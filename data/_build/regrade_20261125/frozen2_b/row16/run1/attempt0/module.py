import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv", "cogs", "xt"]


def combine(df, items, cur_col=None):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["_prio", "_dd", "_ord"], kind="mergesort")
    cols = list(items) + ([cur_col] if cur_col else [])
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["_dd"] = g["_dd"].max()
    out = out.reset_index()
    if cur_col:
        out = out.rename(columns={cur_col: "cur"})
    else:
        out["cur"] = "USD"
    return out


def main():
    # ---------- annual accounts ----------
    am = pd.read_parquet(IN + "ccm_annual.parquet",
                         columns=["GVKEY", "fyear", "datadate"] + ITEMS)
    ad = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                         columns=["GVKEY", "fyear", "datadate", "curncd"] + ITEMS)
    cm = combine(am, ITEMS)
    cd = combine(ad, ITEMS, "curncd")
    d1keys = set(cd["GVKEY"].unique())
    cm = cm[~cm["GVKEY"].isin(d1keys)]
    ann = pd.concat([cm, cd], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet",
                         columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["m"] = pd.to_datetime(fx["datadate"]).dt.to_period("M")
    fx = fx.drop_duplicates(["m", "tocurm"], keep="first")
    fxp = fx.pivot(index="m", columns="tocurm", values="exratm")

    ann["m_fy"] = ann["_dd"].dt.to_period("M")
    usd = fxp["USD"].reindex(ann["m_fy"]).to_numpy() if "USD" in fxp.columns else np.full(len(ann), np.nan)
    cc = np.full(len(ann), np.nan)
    cur = ann["cur"].to_numpy(dtype=object)
    for c in pd.unique(ann["cur"].dropna()):
        if c == "USD":
            continue
        if c in fxp.columns:
            mask = cur == c
            cc[mask] = fxp[c].reindex(ann["m_fy"][mask]).to_numpy()
    fxrate = usd / cc
    fxrate = np.where(ann["cur"].to_numpy(dtype=object) == "USD", 1.0, fxrate)
    fxrate = np.where(pd.isna(ann["cur"]), np.nan, fxrate)
    ann["fx"] = fxrate

    # adjustment amount (reporting currency)
    pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
    debt = ann["dlc"].fillna(0) + ann["dltt"].fillna(0)
    debt = debt.where(ann["dlc"].notna() | ann["dltt"].notna())
    adj = debt + ann["mib"].fillna(0) + pref - ann["che"] - ann["invt"].fillna(0)
    ann["adj_usd"] = adj * ann["fx"]

    ann["avail"] = ann["m_fy"] + 6
    ann = ann[["GVKEY", "fyear", "avail", "adj_usd"]]
    # expand to 12 months
    parts = []
    for k in range(12):
        t = ann.copy()
        t["month"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "month", "avail", "fyear"])
    ex = ex.drop_duplicates(["GVKEY", "month"], keep="last")
    ex = ex[["GVKEY", "month", "adj_usd"]]

    # ---------- link & equity ----------
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["month"] = pd.to_datetime(lk["date"]).dt.to_period("M")
    lk = lk.drop_duplicates(["cusip", "month"], keep="first")
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["month"] = pd.to_datetime(eq["date"]).dt.to_period("M")
    eq = eq.drop_duplicates(["cusip", "month"], keep="first")[["cusip", "month", "mcap"]]

    df = lk[["cusip", "month", "gvkey"]].merge(eq, on=["cusip", "month"], how="left")
    df["GVKEY"] = df["gvkey"].astype("float64")
    ex["GVKEY"] = ex["GVKEY"].astype("float64")
    df = df.merge(ex, on=["GVKEY", "month"], how="left")

    E = df["mcap"].to_numpy(dtype="float64") / 1000.0
    valid = df["mcap"].notna().to_numpy() & (df["mcap"].fillna(0).to_numpy() != 0)
    val = (E + df["adj_usd"].to_numpy(dtype="float64")) / E
    val = np.where(valid & df["gvkey"].notna().to_numpy(), val, np.nan)
    val = np.where(np.isfinite(val), val, np.nan)

    res = pd.DataFrame({
        "cusip": df["cusip"].astype(str),
        "date": df["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]"),
        "value": val.astype("float64"),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
