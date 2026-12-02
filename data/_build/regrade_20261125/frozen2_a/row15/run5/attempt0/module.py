import os
import numpy as np
import pandas as pd

IN = "/inputs/"
COLS = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "che", "dlc", "dltt",
        "invt", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
VALS = ["at", "ceq", "che", "dlc", "dltt", "invt", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]


def load_acc(fn):
    cols = COLS
    df = pd.read_parquet(IN + fn, columns=cols)
    pr = {"P": 0, "C": 1, "J": 2, "N": 3}
    df["_p"] = df["LINKPRIM"].map(pr).fillna(9)
    df = df.sort_values(["GVKEY", "datadate", "_p"], kind="mergesort")
    # coalesce duplicate rows: first non-missing value in link-priority order
    g = df.groupby(["GVKEY", "datadate"], sort=False)[VALS].first().reset_index()
    return g


main = load_acc("ccm_annual.parquet")
d1 = load_acc("ccm_annual_d1.parquet")
# ratio is currency-free as long as all items of a record are in the same currency,
# so keep each record from a single source (main preferred)
d1 = d1.merge(main[["GVKEY", "datadate"]], on=["GVKEY", "datadate"], how="left", indicator=True)
d1 = d1[d1["_merge"] == "left_only"].drop(columns="_merge")
acc = pd.concat([main, d1], ignore_index=True)

acc["datadate"] = pd.to_datetime(acc["datadate"])
for c in VALS:
    acc[c] = acc[c].astype(float)

pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
be = acc["seq"].copy()
be = be.fillna(acc["ceq"] + acc["pstk"].fillna(0.0))
be = be.fillna(acc["at"] - acc["lt"] - acc["mib"].fillna(0.0))
be_ex = be - pref
debt = acc["dlc"].fillna(0.0) + acc["dltt"].fillna(0.0)
debt[acc["dlc"].isna() & acc["dltt"].isna()] = np.nan
num = be + debt + acc["mib"].fillna(0.0) - acc["che"] - acc["invt"].fillna(0.0)
bl = num / be_ex
bl[~(be_ex > 0)] = np.nan
bl = bl.replace([np.inf, -np.inf], np.nan)

acc["bl"] = bl
acc["start"] = acc["datadate"].dt.to_period("M") + 6
acc["start_i"] = acc["start"].astype("int64")
acc = acc[["GVKEY", "datadate", "start_i", "bl"]].dropna(subset=["start_i"])
acc = acc.sort_values(["start_i", "GVKEY", "datadate"], kind="mergesort")
# for equal start month (same gvkey), keep the latest datadate
acc = acc.drop_duplicates(["GVKEY", "start_i"], keep="last")

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
per = link["date"].dt.to_period("M")
link["date"] = per.dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
link["m"] = per.astype("int64")
link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = link["gvkey"].notna()
left = link.loc[has, ["cusip", "date", "m", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("m", kind="mergesort")
acc = acc.rename(columns={"GVKEY": "gvkey"})
acc["gvkey"] = acc["gvkey"].astype("int64")
mg = pd.merge_asof(left, acc[["gvkey", "start_i", "datadate", "bl"]],
                   left_on="m", right_on="start_i", by="gvkey", direction="backward")
ok = mg["m"] <= mg["start_i"] + 11
mg["value"] = np.where(ok, mg["bl"], np.nan)

out = link[["cusip", "date"]].merge(mg[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
