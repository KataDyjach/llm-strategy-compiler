import numpy as np
import pandas as pd

# ---------- link ----------
link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip_in"] = link["cusip"].astype(str)
link["ckey"] = link["cusip_in"].str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["obs"] = link["date"].dt.to_period("M")
link["obs_m"] = (link["obs"].dt.year * 12 + link["obs"].dt.month - 1).astype("int64")
link["gvkey"] = link["gvkey"].astype("Int64")
link = link.drop_duplicates(["ckey", "obs_m"]).reset_index(drop=True)

# ---------- annual accounts (USD + CAD; ratio is currency neutral) ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt", "ebitda"]
a1 = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
acc = pd.concat([a1, a2], ignore_index=True)
acc["datadate"] = pd.to_datetime(acc["datadate"])
# choose the most complete row for each gvkey-datadate, then primary link marker
acc["nn"] = acc[["dlc", "dltt", "ebitda"]].notna().sum(axis=1)
acc["has_e"] = acc["ebitda"].notna().astype(int)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["pr"] = acc["LINKPRIM"].map(prio).fillna(4)
acc = acc.sort_values(["GVKEY", "datadate", "has_e", "nn", "pr"],
                      ascending=[True, True, False, False, True])
acc = acc.drop_duplicates(["GVKEY", "datadate"], keep="first")

debt = acc[["dlc", "dltt"]].sum(axis=1, min_count=1)
ratio = debt / acc["ebitda"]
ratio = ratio.where(acc["ebitda"] > 0)  # non-positive EBITDA: leverage multiple undefined
acc["val"] = ratio.astype(float)
acc["u"] = (acc["datadate"].dt.year * 12 + acc["datadate"].dt.month - 1 + 6).astype("int64")
acc = acc[["GVKEY", "datadate", "u", "val"]].sort_values(["u", "GVKEY"])
# when two fiscal years become usable in the same month keep the newest
acc = acc.sort_values(["GVKEY", "u", "datadate"]).drop_duplicates(["GVKEY", "u"], keep="last")
acc = acc.sort_values("u")

# ---------- as-of match ----------
has = link["gvkey"].notna()
left = link.loc[has, ["ckey", "obs_m", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("obs_m")
m = pd.merge_asof(left, acc.rename(columns={"GVKEY": "gvkey"}),
                  left_on="obs_m", right_on="u", by="gvkey", direction="backward")
m.loc[(m["obs_m"] - m["u"]) > 11, "val"] = np.nan
m = m[["ckey", "obs_m", "val"]]

out = link[["cusip_in", "ckey", "date", "obs_m"]].merge(m, on=["ckey", "obs_m"], how="left")
out["date"] = (out["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
res = pd.DataFrame({
    "cusip": out["cusip_in"].astype(str),
    "date": out["date"],
    "value": out["val"].astype("float64"),
})
res = res.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
