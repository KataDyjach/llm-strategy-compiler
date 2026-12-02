import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

ITEMS = ["dlc", "dltt", "ebitda"]


def load_annual(fname):
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    df = pd.read_parquet(IN + fname, columns=cols)
    df["order"] = np.arange(len(df))
    df["datadate"] = pd.to_datetime(df["datadate"])
    return df


def combine(df):
    """Combine records per GVKEY/fyear item by item with priority rules."""
    df = df.copy()
    df["prio"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "prio", "datadate", "order"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    res = g[ITEMS].first()  # first non-null per item in sorted order
    res["datadate"] = g["datadate"].max()
    return res.reset_index()


main = load_annual("ccm_annual.parquet")
d1 = load_annual("ccm_annual_d1.parquet")
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
acc = pd.concat([combine(main), combine(d1)], ignore_index=True)

# availability month index: month of datadate + 6
acc["a"] = acc["datadate"].dt.year * 12 + (acc["datadate"].dt.month - 1) + 6
debt = acc[["dlc", "dltt"]].sum(axis=1, min_count=1)
acc["debt"] = debt
acc["ebitda"] = acc["ebitda"]
acc = acc[["GVKEY", "a", "fyear", "debt", "ebitda"]].sort_values(["a", "fyear"], kind="mergesort")
acc = acc.rename(columns={"GVKEY": "gvkey"})
acc["gvkey"] = acc["gvkey"].astype("int64")

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["date"] = pd.to_datetime(link["date"])
link["obs"] = link["date"].dt.year * 12 + (link["date"].dt.month - 1)
link["ckey"] = link["cusip"].astype(str).str.strip().str.upper()
link["row"] = np.arange(len(link))

has = link["gvkey"].notna()
left = link.loc[has, ["row", "gvkey", "obs"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("obs", kind="mergesort")

m = pd.merge_asof(left, acc, left_on="obs", right_on="a", by="gvkey",
                  direction="backward", allow_exact_matches=True)
ok = (m["obs"] <= m["a"] + 11) & m["a"].notna()
val = np.where(ok & (m["ebitda"] > 0) & m["debt"].notna(), m["debt"] / m["ebitda"], np.nan)
m["value"] = val

link["value"] = np.nan
link.loc[m["row"].values, "value"] = m["value"].values

out = pd.DataFrame({
    "cusip": link["cusip"].astype(str),
    "date": (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
    "value": link["value"].astype("float64"),
})
out = out.drop_duplicates(["cusip", "date"], keep="first")
out["value"] = out["value"].replace([np.inf, -np.inf], np.nan)
out.to_parquet(OUT, index=False)
