import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["dlc", "dltt", "ebitda"]


def combine(df):
    df = df.copy()
    df["order"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"])
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "dd", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[ITEMS].first()          # first observed (non-null) value per item
    out["dd"] = g["dd"].max()       # latest datadate
    return out.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d1_a = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    ann = pd.concat([combine(main_a), combine(d1_a)], ignore_index=True)

    # total debt and ratio
    dlc, dltt = ann["dlc"], ann["dltt"]
    debt = dlc.fillna(0) + dltt.fillna(0)
    debt = debt.where(dlc.notna() | dltt.notna())
    eb = ann["ebitda"]
    ann["val"] = np.where(eb > 0, debt / eb.where(eb > 0), np.nan)
    ann["avail"] = ann["dd"].dt.year * 12 + ann["dd"].dt.month - 1 + 6

    # expand to 12 usable months
    parts = []
    for k in range(12):
        t = ann[["GVKEY", "fyear", "avail", "val"]].copy()
        t["m"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "m", "avail", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")  # latest availability, later fyear
    ex = ex[["GVKEY", "m", "val"]].rename(columns={"GVKEY": "gvkey"})
    ex["gvkey"] = ex["gvkey"].astype("int64")

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["m"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
    link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

    has = link["gvkey"].notna()
    left = link[has].copy()
    left["gvkey"] = left["gvkey"].astype("int64")
    left = left.merge(ex, on=["gvkey", "m"], how="left")
    res = link[["cusip", "date"]].copy()
    res["value"] = np.nan
    res.loc[has.values, "value"] = left["val"].to_numpy(dtype="float64")
    res["value"] = res["value"].astype("float64")

    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
