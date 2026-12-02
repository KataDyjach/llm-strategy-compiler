import numpy as np
import pandas as pd
import os

IN = "/inputs/"


def ym_from_ts(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def load_annual():
    cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "mib", "pstk",
            "pstkl", "pstkrv", "che", "invt"]
    a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    a["cur"] = "USD"
    a["src"] = 0
    d = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    d["cur"] = "CAD"
    d = d.drop(columns=["curncd"])
    d["src"] = 1
    df = pd.concat([a, d], ignore_index=True)
    rank = {"P": 0, "C": 1, "J": 2, "N": 3}
    df["lr"] = df["LINKPRIM"].map(rank).fillna(4)
    df = df.sort_values(["GVKEY", "datadate", "src", "lr"], kind="mergesort")
    vals = ["dlc", "dltt", "mib", "pstk", "pstkl", "pstkrv", "che", "invt"]
    # one record per gvkey/datadate/src: first non-missing in priority order
    g = df.groupby(["GVKEY", "datadate", "src"], sort=False)
    r = g[vals + ["cur"]].first().reset_index()
    # main file preferred over CAD file for same gvkey/datadate
    r = r.sort_values(["GVKEY", "datadate", "src"], kind="mergesort")
    r = r.drop_duplicates(["GVKEY", "datadate"], keep="first")
    r["dd"] = pd.to_datetime(r["datadate"])

    # fx
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
    fx["dd"] = pd.to_datetime(fx["datadate"])
    fp = fx.pivot_table(index="dd", columns="tocurm", values="exratm", aggfunc="first").sort_index()
    fp["usd_per_cad"] = fp["USD"] / fp["CAD"]
    fp = fp[["usd_per_cad"]].dropna().reset_index()
    r = r.sort_values("dd")
    r = pd.merge_asof(r, fp, on="dd", direction="backward")
    fac = np.where(r["cur"] == "CAD", r["usd_per_cad"], 1.0)
    r["fac"] = fac

    debt_any = r["dlc"].notna() | r["dltt"].notna()
    debt = r["dlc"].fillna(0) + r["dltt"].fillna(0)
    debt = debt.where(debt_any)
    pref = r["pstkrv"].fillna(r["pstkl"]).fillna(r["pstk"]).fillna(0)
    net = debt + r["mib"].fillna(0) + pref - r["che"].fillna(0) - r["invt"].fillna(0)
    r["net"] = net * r["fac"]  # NaN if fx missing for CAD or debt missing
    r["avail"] = ym_from_ts(r["dd"]) + 6
    out = r[["GVKEY", "avail", "dd", "net"]].rename(columns={"GVKEY": "gvkey"})
    out["gvkey"] = out["gvkey"].astype("int64")
    # if multiple records share avail (cannot normally), keep latest datadate
    out = out.sort_values(["gvkey", "avail", "dd"]).drop_duplicates(["gvkey", "avail"], keep="last")
    return out.sort_values("avail").reset_index(drop=True)


def main():
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    link["ym"] = ym_from_ts(pd.to_datetime(link["date"]))
    eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
    eq["ym"] = ym_from_ts(eq["date"])
    link = link.drop(columns=["date"]).drop_duplicates(["cusip", "ym"])
    eq = eq.drop_duplicates(["cusip", "ym"])

    df = eq.merge(link, on=["cusip", "ym"], how="left")

    # company equity value (millions USD)
    ce = df[["permco", "ym", "permno", "mcap"]].dropna()
    ce = ce.drop_duplicates(["permco", "ym", "permno"])
    ce = ce[ce["mcap"] > 0]
    ce["permco"] = ce["permco"].astype("int64")
    gg = ce.groupby(["permco", "ym"])["mcap"]
    agg = pd.DataFrame({"s": gg.sum(), "n": gg.size(), "mn": gg.min(), "mx": gg.max()})
    agg["E"] = np.where((agg["n"] > 1) & (agg["mn"] == agg["mx"]), agg["mn"], agg["s"]) / 1000.0
    agg = agg[["E"]].reset_index()
    df["permco_i"] = df["permco"].astype("float64")
    agg["permco_i"] = agg["permco"].astype("float64")
    df = df.merge(agg[["permco_i", "ym", "E"]], on=["permco_i", "ym"], how="left")

    # accounts
    ann = load_annual()
    df["gv"] = df["gvkey"].astype("float64")
    has = df["gv"].notna()
    left = df.loc[has, ["cusip", "ym", "gv"]].copy()
    left["gvkey"] = left["gv"].astype("int64")
    left = left.sort_values("ym")
    m = pd.merge_asof(left, ann.rename(columns={"avail": "ym"})[["gvkey", "ym", "net"]].assign(av=ann["avail"].values),
                      on="ym", by="gvkey", direction="backward")
    m.loc[m["ym"] > m["av"] + 11, "net"] = np.nan
    df["net"] = np.nan
    df = df.drop(columns=["gv"])
    netmap = m.set_index(["cusip", "ym"])["net"]
    idx = pd.MultiIndex.from_arrays([df["cusip"], df["ym"]])
    df["net"] = netmap.reindex(idx).values

    E = df["E"].values
    val = (E + df["net"].values) / E
    val = np.where(np.isfinite(val) & (E > 0), val, np.nan)
    res = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"],
                        "value": val.astype("float64")})
    res = res.drop_duplicates(["cusip", "date"])
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
