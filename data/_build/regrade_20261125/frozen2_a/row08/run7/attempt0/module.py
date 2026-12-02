import os
import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"


def mon_idx(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def load_quarterly():
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"]
    a = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols)
    a["fx"] = 1.0
    b = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols + ["curncdq"])
    b["curncdq"] = b["curncdq"].fillna("CAD")
    b = b[b["curncdq"] == "CAD"].drop(columns="curncdq")
    b["fx"] = np.nan  # to be filled with USD per CAD
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])].copy()
    fx["m"] = mon_idx(pd.to_datetime(fx["datadate"]))
    fx = fx.drop_duplicates(["m", "tocurm"]).pivot(index="m", columns="tocurm", values="exratm")
    rate = (fx["USD"] / fx["CAD"]).rename("rate")
    b["dd"] = pd.to_datetime(b["datadate"], errors="coerce")
    b["m"] = mon_idx(b["dd"])
    b["fx"] = b["m"].map(rate)
    b = b.drop(columns=["dd", "m"])
    q = pd.concat([a, b], ignore_index=True)
    q["niq"] = q["niq"] * q["fx"]
    q = q.drop(columns="fx")
    q["datadate"] = pd.to_datetime(q["datadate"], errors="coerce")
    q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
    q = q.dropna(subset=["datadate", "fyearq", "fqtr"])
    q = q.rename(columns={"GVKEY": "gvkey"})
    # dedupe (gvkey, datadate): latest report date row, non-missing values preferred
    q = q.sort_values(["gvkey", "datadate", "rdq"], na_position="first")
    q = q.groupby(["gvkey", "datadate"], as_index=False).last()
    # dedupe fiscal position
    q["q"] = (q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64"))
    q = q.sort_values(["gvkey", "q", "datadate"]).drop_duplicates(["gvkey", "q"], keep="last")
    return q


def main():
    q = load_quarterly()
    # trailing four fiscal positions
    base = q[["gvkey", "q", "niq"]]
    ttm = q["niq"].copy()
    for k in (1, 2, 3):
        sh = base.copy()
        sh["q"] = sh["q"] + k
        sh = sh.rename(columns={"niq": "n%d" % k})
        q = q.merge(sh, on=["gvkey", "q"], how="left")
        ttm = None
    q["ttm"] = q[["niq", "n1", "n2", "n3"]].sum(axis=1, skipna=False)

    # usable month
    dd_m = mon_idx(q["datadate"])
    rd_ok = q["rdq"].notna() & (q["rdq"] >= q["datadate"])
    u = np.where(rd_ok, mon_idx(q["rdq"].fillna(q["datadate"])), dd_m + 4)
    q["u"] = u.astype("int64")
    q["dn"] = q["datadate"].astype("int64")
    q = q.sort_values(["gvkey", "u", "dn"]).reset_index(drop=True)
    # keep quarters that become the newest-by-fiscal-date when usable
    prev_max = q.groupby("gvkey")["dn"].cummax().groupby(q["gvkey"]).shift(1)
    keep = prev_max.isna() | (q["dn"] > prev_max)
    r = q.loc[keep, ["gvkey", "u", "ttm"]].sort_values("u").reset_index(drop=True)

    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    eq["ck"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = mon_idx(pd.to_datetime(eq["date"]))
    lk["ck"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = mon_idx(pd.to_datetime(lk["date"]))
    lk = lk.dropna(subset=["gvkey"]).drop_duplicates(["ck", "m"])
    lk["gvkey"] = lk["gvkey"].astype("int64")
    eq = eq.drop_duplicates(["ck", "m"])
    df = eq.merge(lk[["ck", "m", "gvkey"]], on=["ck", "m"], how="left")

    has = df["gvkey"].notna()
    left = df.loc[has, ["gvkey", "m"]].copy()
    left["gvkey"] = left["gvkey"].astype("int64")
    left["idx"] = left.index
    left = left.sort_values("m")
    mg = pd.merge_asof(left, r.rename(columns={"u": "m"}).assign(u=lambda x: x["m"]),
                       on="m", by="gvkey", direction="backward")
    mg.loc[(mg["m"] - mg["u"]) >= 6, "ttm"] = np.nan
    ttm_s = pd.Series(np.nan, index=df.index)
    ttm_s.loc[mg["idx"].values] = mg["ttm"].values

    mcap = df["mcap"].where(df["mcap"] > 0)
    val = ttm_s * 1000.0 / mcap  # NI in millions -> thousands USD
    val = val.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame({
        "cusip": df["cusip"].astype(str),
        "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
        "value": val.astype("float64"),
    })
    os.makedirs(OUT, exist_ok=True)
    out.to_parquet(OUT + "result.parquet", index=False)


main()
