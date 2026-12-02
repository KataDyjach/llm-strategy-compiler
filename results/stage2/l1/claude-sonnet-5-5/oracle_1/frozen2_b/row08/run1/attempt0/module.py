import numpy as np
import pandas as pd

IN = "/inputs/"


def norm_cusip(s):
    return s.astype("object").astype(str).str.strip().str.upper()


def mnum(ts):
    return (ts.dt.year * 12 + ts.dt.month - 1).astype("int64")


def build_quarters():
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "niq"]
    main = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols)
    d1 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols + ["curncdq"])
    d1_g = set(d1["GVKEY"].unique())
    main = main[~main["GVKEY"].isin(d1_g)].copy()
    main["cur"] = "USD"
    d1["cur"] = d1["curncdq"].fillna("CAD")
    d1 = d1.drop(columns=["curncdq"])
    q = pd.concat([main, d1], ignore_index=True)
    q["order"] = np.arange(len(q))
    q["datadate"] = pd.to_datetime(q["datadate"], errors="coerce")
    q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
    q = q.dropna(subset=["datadate", "fyearq", "fqtr"])
    q["prio"] = q["cogsq"].isna().astype(int)
    q = q.sort_values(["GVKEY", "datadate", "prio", "order"], kind="mergesort")
    keys = ["GVKEY", "datadate"]
    g = q.groupby(keys, sort=False)
    first = g[["niq", "rdq", "cur"]].first()
    fy = g[["fyearq", "fqtr"]].nth(0)
    fy = q.loc[fy.index, keys + ["fyearq", "fqtr"]].set_index(keys)
    c = first.join(fy).reset_index()
    c["idx"] = 4 * c["fyearq"].astype("int64") + c["fqtr"].astype("int64")
    c = c.sort_values(["GVKEY", "idx", "datadate"], kind="mergesort").reset_index(drop=True)

    # positions
    gv = c["GVKEY"].to_numpy()
    idx = c["idx"].to_numpy()
    pos = np.empty(len(c), dtype=np.int64)
    prev_g = None
    prev_p = 0
    for i in range(len(c)):
        if gv[i] != prev_g:
            p = idx[i]
            prev_g = gv[i]
        else:
            p = idx[i] if idx[i] > prev_p else prev_p + 1
        pos[i] = p
        prev_p = p
    c["pos"] = pos
    c["rank"] = c.groupby("GVKEY").cumcount()

    # window sum
    s = c["niq"].copy() * 1.0
    base = c[["GVKEY", "pos"]]
    tot = c["niq"].to_numpy().astype(float).copy()
    for k in (1, 2, 3):
        right = c[["GVKEY", "pos", "niq"]].copy()
        right["pos"] = right["pos"] + k
        right = right.rename(columns={"niq": "nk"})
        m = base.merge(right, on=["GVKEY", "pos"], how="left")
        tot = tot + m["nk"].to_numpy()
    c["nsum"] = tot  # NaN if any missing

    # usable month
    dd_m = mnum(c["datadate"])
    use_rdq = c["rdq"].notna() & (c["rdq"] >= c["datadate"])
    rd_m = mnum(c["rdq"].fillna(c["datadate"]))
    c["m0"] = np.where(use_rdq, rd_m, dd_m + 4)
    c["qm"] = dd_m

    # fx
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["datadate"] = pd.to_datetime(fx["datadate"], errors="coerce")
    fx = fx.dropna(subset=["datadate", "exratm"])
    fx["qm"] = mnum(fx["datadate"])
    fx = fx.groupby(["qm", "tocurm"], sort=False)["exratm"].first().unstack("tocurm")
    usd = fx["USD"] if "USD" in fx.columns else pd.Series(np.nan, index=fx.index)

    fxv = np.full(len(c), np.nan)
    is_usd = (c["cur"] == "USD").to_numpy()
    fxv[is_usd] = 1.0
    for cur in c.loc[~is_usd, "cur"].dropna().unique():
        if cur not in fx.columns:
            continue
        rate = usd / fx[cur]
        sel = (c["cur"] == cur).to_numpy()
        fxv[sel] = c.loc[sel, "qm"].map(rate).to_numpy()
    c["fx"] = fxv
    c["ni_usd"] = c["nsum"] * c["fx"]
    return c[["GVKEY", "rank", "m0", "ni_usd"]]


def main():
    c = build_quarters()
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = norm_cusip(link["cusip"])
    link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
    link["mn"] = mnum(link["date"])
    link["gvkey"] = link["gvkey"].astype("Int64")
    link = link.drop_duplicates(["cusip", "mn"]).reset_index(drop=True)

    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = norm_cusip(eq["cusip"])
    eq["mn"] = mnum(pd.to_datetime(eq["date"]))
    eq = eq.drop_duplicates(["cusip", "mn"])[["cusip", "mn", "mcap"]]
    link = link.merge(eq, on=["cusip", "mn"], how="left")

    # newest usable quarter per (gvkey, month)
    ev = c[["GVKEY", "m0", "rank"]].sort_values(["GVKEY", "m0", "rank"], kind="mergesort")
    ev["best"] = ev.groupby("GVKEY")["rank"].cummax()
    ev = ev.sort_values("m0", kind="mergesort")[["GVKEY", "m0", "best"]]
    ev["m0"] = ev["m0"].astype("int64")

    gm = link.loc[link["gvkey"].notna(), ["gvkey", "mn"]].drop_duplicates()
    gm["GVKEY"] = gm["gvkey"].astype("int64")
    gm = gm[["GVKEY", "mn"]].sort_values("mn", kind="mergesort").reset_index(drop=True)
    res = pd.merge_asof(gm, ev, left_on="mn", right_on="m0", by="GVKEY", direction="backward")
    res = res.dropna(subset=["best"])
    res["rank"] = res["best"].astype("int64")
    res = res.merge(c.rename(columns={"m0": "m0q"})[["GVKEY", "rank", "m0q", "ni_usd"]],
                    on=["GVKEY", "rank"], how="left")
    res = res[res["mn"] <= res["m0q"] + 5]
    res = res[["GVKEY", "mn", "ni_usd"]]

    link["GVKEY"] = link["gvkey"].astype("float64")
    res["GVKEY"] = res["GVKEY"].astype("float64")
    link = link.merge(res, on=["GVKEY", "mn"], how="left")
    mc = link["mcap"].astype(float)
    mc = mc.where(mc != 0)
    val = link["ni_usd"].astype(float) / (mc / 1000.0)
    val = val.replace([np.inf, -np.inf], np.nan)
    out = pd.DataFrame({
        "cusip": link["cusip"].astype(str),
        "date": (link["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]"),
        "value": val.astype("float64"),
    })
    out = out.drop_duplicates(["cusip", "date"])
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
