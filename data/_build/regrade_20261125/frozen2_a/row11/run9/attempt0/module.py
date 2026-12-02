import os
import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"


def month_idx(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def main():
    # ---------------- link ----------------
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
    link["M"] = month_idx(link["date"])
    link["gvkey"] = link["gvkey"].astype("Int64")

    # ---------------- FX ----------------
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["datadate"] = pd.to_datetime(fx["datadate"])
    fx["m"] = month_idx(fx["datadate"])
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
    fxp = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="last").sort_index()
    full = pd.RangeIndex(int(fxp.index.min()), int(fxp.index.max()) + 1)
    fxp = fxp.reindex(full).ffill()
    cad_usd = (fxp["USD"] / fxp["CAD"]).rename("cad_usd")  # USD per CAD

    # ---------------- annual accounts ----------------
    cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
    a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    a1["cad"] = False
    a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    a2["cad"] = True
    a2 = a2.drop(columns=["curncd"])
    a = pd.concat([a1, a2], ignore_index=True)
    a["datadate"] = pd.to_datetime(a["datadate"])
    rank = {"P": 0, "C": 1, "J": 2, "N": 3}
    a["rk"] = a["LINKPRIM"].map(rank).fillna(4)
    a["nn"] = a["dlc"].notna().astype(int) + a["dltt"].notna().astype(int)
    a = a.sort_values(["GVKEY", "datadate", "nn", "rk"], ascending=[True, True, False, True])
    g = a.groupby(["GVKEY", "datadate"], sort=False)
    acc = g.agg(dlc=("dlc", "first"), dltt=("dltt", "first"), cad=("cad", "first")).reset_index()

    both_na = acc["dlc"].isna() & acc["dltt"].isna()
    acc["debt"] = acc["dlc"].fillna(0.0) + acc["dltt"].fillna(0.0)
    acc.loc[both_na, "debt"] = np.nan
    acc["dm"] = month_idx(acc["datadate"])
    acc = acc.merge(cad_usd, left_on="dm", right_index=True, how="left")
    conv = np.where(acc["cad"], acc["cad_usd"], 1.0)
    acc["debt"] = acc["debt"] * conv

    acc["m0"] = acc["dm"] + 6  # first usable month
    acc = acc[["GVKEY", "m0", "debt", "datadate"]].sort_values("m0")
    acc["GVKEY"] = acc["GVKEY"].astype("int64")

    # ---------------- as-of match ----------------
    left = link.loc[link["gvkey"].notna(), ["gvkey", "M"]].drop_duplicates().copy()
    left["gvkey"] = left["gvkey"].astype("int64")
    left = left.sort_values("M")
    res = pd.merge_asof(left, acc.rename(columns={"GVKEY": "gvkey"}),
                        left_on="M", right_on="m0", by="gvkey", direction="backward")
    ok = res["M"] <= res["m0"] + 11
    res["value"] = np.where(ok, res["debt"], np.nan)
    res = res[["gvkey", "M", "value"]]

    out = link[["cusip", "date", "gvkey", "M"]].copy()
    out["gvkey"] = out["gvkey"].astype("float64")
    res["gvkey"] = res["gvkey"].astype("float64")
    out = out.merge(res, on=["gvkey", "M"], how="left")
    out["date"] = out["date"] + pd.offsets.MonthEnd(0)
    out = out[["cusip", "date", "value"]]
    out["value"] = out["value"].astype("float64")
    out = out.drop_duplicates(["cusip", "date"], keep="first")

    os.makedirs(OUT, exist_ok=True)
    out.to_parquet(OUT + "result.parquet", index=False)


main()
