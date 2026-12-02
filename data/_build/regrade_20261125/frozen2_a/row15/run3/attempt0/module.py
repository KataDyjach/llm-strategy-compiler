import numpy as np
import pandas as pd

cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "che", "dlc", "dltt", "invt",
        "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
a1["src"] = 0
a2["src"] = 1
ann = pd.concat([a1, a2], ignore_index=True)
# The ratio is scale-free, so the reporting currency does not matter.
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["pr"] = ann["LINKPRIM"].map(prio).fillna(4)
ann = ann.sort_values(["GVKEY", "datadate", "src", "pr"], kind="mergesort")
items = ["at", "ceq", "che", "dlc", "dltt", "invt", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
# first non-missing value per item across duplicate rows
ann = ann.groupby(["GVKEY", "datadate"], as_index=False, sort=False)[items].first()

def z(s):
    return s.fillna(0.0)

pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = ann["seq"]
eq = eq.fillna(ann["ceq"] + z(ann["pstk"]).where(ann["ceq"].notna()))
eq = eq.fillna(ann["at"] - ann["lt"] - z(ann["mib"]))
debt = ann["dlc"].fillna(0.0) + ann["dltt"].fillna(0.0)
debt = debt.where(ann["dlc"].notna() | ann["dltt"].notna())
num = eq + debt + z(ann["mib"]) - ann["che"] - z(ann["invt"])
den = eq - pref
val = num / den.where(den > 0)
val = val.replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(ann["datadate"])
ann_df = pd.DataFrame({
    "gvkey": ann["GVKEY"].astype("int64"),
    "use": (dd.dt.year * 12 + dd.dt.month - 1 + 6).astype("int64"),
    "val": val.astype("float64"),
    "dmi": (dd.dt.year * 12 + dd.dt.month - 1).astype("int64"),
})
ann_df = ann_df.sort_values("use", kind="mergesort").reset_index(drop=True)

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["mi"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = link["gvkey"].notna()
left = link.loc[has, ["cusip", "date", "mi", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left["pos"] = left.index
left = left.sort_values("mi", kind="mergesort")
m = pd.merge_asof(left, ann_df.rename(columns={"val": "v"}), left_on="mi", right_on="use",
                  left_by="gvkey", right_by="gvkey", direction="backward")
# usable for twelve calendar months counting the first usable month
ok = m["mi"] <= m["use"] + 11
m["v"] = m["v"].where(ok)
res = pd.Series(np.nan, index=link.index)
res.loc[m["pos"].values] = m["v"].values

out = pd.DataFrame({"cusip": link["cusip"].astype(str), "date": link["date"],
                    "value": res.astype("float64").values})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
