import numpy as np
import pandas as pd

IN = "/inputs/"


def load_family(fname, extra_cols):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq", "cogsq"]
    df = pd.read_parquet(IN + fname, columns=cols)
    df["_ord"] = np.arange(len(df))
    return df


def combine(df):
    df = df.dropna(subset=["datadate", "fyearq", "fqtr"]).copy()
    df["_pri"] = np.where(df["cogsq"].notna(), 0, 1)
    df = df.sort_values(["GVKEY", "datadate", "_pri", "_ord"], kind="stable")
    # groupby.first takes first non-null per column; fyearq/fqtr are non-null
    g = df.groupby(["GVKEY", "datadate"], sort=False)[["fyearq", "fqtr", "rdq", "atq", "saleq"]].first()
    return g.reset_index()


def main():
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
    link["mend"] = link["date"] + pd.offsets.MonthEnd(0)
    link["tm"] = link["mend"].dt.year * 12 + link["mend"].dt.month - 1

    main_q = load_family("ccm_quarterly.parquet", None)
    d1_q = load_family("ccm_quarterly_d1.parquet", None)
    d1_keys = set(d1_q["GVKEY"].unique())
    main_q = main_q[~main_q["GVKEY"].isin(d1_keys)]
    q = pd.concat([combine(main_q), combine(d1_q)], ignore_index=True)

    gv_link = set(link["gvkey"].dropna().astype("int64").unique())
    q = q[q["GVKEY"].isin(gv_link)].copy()

    q["dd"] = pd.to_datetime(q["datadate"], errors="coerce")
    q = q.dropna(subset=["dd"])
    q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
    q["idx"] = 4 * q["fyearq"].astype("int64") + q["fqtr"].astype("int64")
    atq = q["atq"].where(q["atq"] != 0)
    q["ratio"] = (q["saleq"] / atq).replace([np.inf, -np.inf], np.nan)

    ddm = q["dd"].dt.year * 12 + q["dd"].dt.month - 1
    use_rd = q["rd"].notna() & (q["rd"] >= q["dd"])
    rdm = q["rd"].dt.year * 12 + q["rd"].dt.month - 1
    q["m0"] = np.where(use_rd, rdm, ddm + 4)
    q["m0"] = q["m0"].astype("int64")

    q = q.sort_values(["GVKEY", "idx", "dd"], kind="stable")

    # observations
    lk = link.dropna(subset=["gvkey"]).copy()
    lk["gvkey"] = lk["gvkey"].astype("int64")
    obs_groups = {k: (v.index.values, v["tm"].values) for k, v in lk.groupby("gvkey")}

    link["value"] = np.nan
    vals = np.full(len(link), np.nan)
    pos_of_index = pd.Series(np.arange(len(link)), index=link.index)

    for gv, g in q.groupby("GVKEY", sort=False):
        if gv not in obs_groups:
            continue
        idx = g["idx"].values.astype("int64")
        dup = np.concatenate([[0], (idx[1:] == idx[:-1]).astype("int64")])
        pos = idx + np.cumsum(dup)
        pmin, pmax = pos.min(), pos.max()
        grid = np.full(pmax - pmin + 1, np.nan)
        grid[pos - pmin] = g["ratio"].values
        sd = pd.Series(grid).rolling(80, min_periods=10).std(ddof=1)
        avg = sum(sd.shift(k) for k in (1, 2, 3, 4)) / 4.0
        qval = avg.values[pos - pmin]

        m0 = g["m0"].values
        n = len(g)
        rank = np.arange(n)  # already sorted by (idx, dd)
        order = np.argsort(m0, kind="stable")
        m0s = m0[order]
        cmax = np.maximum.accumulate(rank[order])

        lidx, tm = obs_groups[gv]
        j = np.searchsorted(m0s, tm, side="right") - 1
        ok = j >= 0
        jj = np.where(ok, j, 0)
        r = cmax[jj]
        valid = ok & (tm <= m0[r] + 5)
        v = np.where(valid, qval[r], np.nan)
        vals[pos_of_index.loc[lidx].values] = v

    out = pd.DataFrame({
        "cusip": link["cusip"].astype(str).values,
        "date": link["mend"].values.astype("datetime64[ns]"),
        "value": vals.astype("float64"),
    })
    out = out.drop_duplicates(subset=["cusip", "date"], keep="first")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
