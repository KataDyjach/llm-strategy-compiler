import pandas as pd
import numpy as np
import os

cols = ["GVKEY", "fyear", "datadate", "cogs", "xt", "dlc", "dltt", "ebitda"]


def load(path):
    df = pd.read_parquet(path, columns=cols)
    df["order"] = np.arange(len(df))
    return df


main = load("/inputs/ccm_annual.parquet")
d1 = load("/inputs/ccm_annual_d1.parquet")
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]


def combine(df):
    df = df.copy()
    df["dd"] = pd.to_datetime(df["datadate"])
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "dd", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    res = g[["dlc", "dltt", "ebitda"]].first()  # first observed (non-null) value per item
    res["dd"] = g["dd"].max()
    return res.reset_index()


rec = pd.concat([combine(main), combine(d1)], ignore_index=True)
rec["avail"] = rec["dd"].dt.year * 12 + rec["dd"].dt.month - 1 + 6
# total debt
rec["debt"] = rec[["dlc", "dltt"]].sum(axis=1, min_count=1)
rec["val"] = np.where(rec["ebitda"] > 0, rec["debt"] / rec["ebitda"], np.nan)
rec = rec[["GVKEY", "fyear", "avail", "val"]]

# expand each record over 12 usable months
k = np.arange(12)
exp = rec.loc[rec.index.repeat(12)].reset_index(drop=True)
exp["m"] = exp["avail"].values + np.tile(k, len(rec))
exp = exp.sort_values(["GVKEY", "m", "avail", "fyear"])
exp = exp.drop_duplicates(["GVKEY", "m"], keep="last")[["GVKEY", "m", "val"]]
exp = exp.rename(columns={"GVKEY": "gvkey"})

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["m"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["gvkey"] = link["gvkey"].astype("Int64")

has = link["gvkey"].notna()
link["gk"] = link["gvkey"].fillna(-1).astype("int64")
exp["gvkey"] = exp["gvkey"].astype("int64")
out = link.merge(exp.rename(columns={"gvkey": "gk"}), on=["gk", "m"], how="left")
out.loc[~has.values if len(out) == len(has) else out["gk"] < 0, "val"] = np.nan
out = out.drop_duplicates(["cusip", "date"])
res = pd.DataFrame({
    "cusip": out["cusip"].astype(str),
    "date": out["date"],
    "value": out["val"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
