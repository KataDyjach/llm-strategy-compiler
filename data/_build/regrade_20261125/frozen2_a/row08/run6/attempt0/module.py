import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(s):
    d = pd.to_datetime(s, errors="coerce")
    return (d.dt.year * 12 + d.dt.month - 1)


def load_q():
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"]
    a = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols)
    a["cur"] = "USD"
    b = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols + ["curncdq"])
    b["cur"] = b["curncdq"].fillna("CAD")
    b = b.drop(columns="curncdq")
    q = pd.concat([a, b], ignore_index=True)
    q["dd"] = pd.to_datetime(q["datadate"], errors="coerce")
    q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
    q = q.dropna(subset=["dd"])
    # collapse duplicates on (GVKEY, datadate): first non-missing value per column
    q = q.sort_values(["GVKEY", "dd", "rd"], na_position="last")
    q = q.groupby(["GVKEY", "dd"], as_index=False).first()
    return q


def main():
    q = load_q()
    # FX: USD per CAD
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
    fx["m"] = midx(fx["datadate"])
    fp = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="last")
    cadusd = (fp["USD"] / fp["CAD"]).rename("r")
    q["m_dd"] = (q["dd"].dt.year * 12 + q["dd"].dt.month - 1)
    q = q.merge(cadusd, left_on="m_dd", right_index=True, how="left")
    is_usd = q["cur"].eq("USD")
    q["ni"] = np.where(is_usd, q["niq"], q["niq"] * q["r"])
    q.loc[~is_usd & q["r"].isna(), "ni"] = np.nan
    q["pos"] = q["fyearq"] * 4 + q["fqtr"]
    # one row per (gvkey,pos): keep latest datadate
    q = q.sort_values(["GVKEY", "pos", "dd"]).drop_duplicates(["GVKEY", "pos"], keep="last")
    # trailing four positions
    key = q.set_index(["GVKEY", "pos"])["ni"]
    ttm = q["ni"].copy()
    for k in (1, 2, 3):
        idx = pd.MultiIndex.from_arrays([q["GVKEY"], q["pos"] - k])
        ttm = ttm + key.reindex(idx).values
    q["ttm"] = ttm.values
    # usable month
    use = np.where(q["rd"].notna() & (q["rd"] >= q["dd"]),
                   q["rd"].dt.year * 12 + q["rd"].dt.month - 1,
                   q["m_dd"] + 4)
    q["m0"] = use.astype("int64")
    q["ddn"] = q["dd"].values.astype("datetime64[D]").astype("int64")

    qs = q.sort_values(["GVKEY", "m0", "ddn"])
    qs["cmax"] = qs.groupby("GVKEY")["ddn"].cummax()
    right = qs[["GVKEY", "m0", "cmax"]].rename(columns={"m0": "t"})
    right = right.sort_values(["t", "GVKEY"])
    qinfo = q[["GVKEY", "ddn", "m0", "ttm"]].rename(columns={"ddn": "cmax", "m0": "m0_own"})

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["t"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype("int64")
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["t"] = (eq["date"].dt.year * 12 + eq["date"].dt.month - 1).astype("int64")
    eq = eq.drop(columns="date").drop_duplicates(["cusip", "t"])
    link = link.drop_duplicates(["cusip", "t"])
    df = link.merge(eq, on=["cusip", "t"], how="left")

    gv = df[["gvkey", "t"]].dropna().drop_duplicates()
    gv["GVKEY"] = gv["gvkey"].astype("int64")
    left = gv[["GVKEY", "t"]].sort_values(["t", "GVKEY"])
    m = pd.merge_asof(left, right, on="t", by="GVKEY", direction="backward")
    m = m.merge(qinfo, on=["GVKEY", "cmax"], how="left")
    ok = m["cmax"].notna() & (m["t"] <= m["m0_own"] + 5)
    m["ttm_ok"] = np.where(ok, m["ttm"], np.nan)
    m = m[["GVKEY", "t", "ttm_ok"]]

    df["GVKEY"] = df["gvkey"].astype("Int64")
    df = df.merge(m.assign(GVKEY=m["GVKEY"].astype("Int64")), on=["GVKEY", "t"], how="left")
    mcap_m = df["mcap"] / 1000.0
    val = df["ttm_ok"] / mcap_m.where(mcap_m > 0)
    val = val.replace([np.inf, -np.inf], np.nan).astype("float64")
    year = (df["t"] // 12).astype(int)
    mon = (df["t"] % 12 + 1).astype(int)
    date = (pd.to_datetime(dict(year=year, month=mon, day=1)) + pd.offsets.MonthEnd(0))
    out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": date.astype("datetime64[ns]"),
                        "value": val.values})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
