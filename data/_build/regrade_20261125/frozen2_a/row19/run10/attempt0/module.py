import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- link ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"]).astype("datetime64[ns]")
lk["mper"] = lk["date"].dt.year * 12 + (lk["date"].dt.month - 1)
lk["gvkey"] = lk["gvkey"].astype("Int64")
lk = lk.drop_duplicates(["cusip", "mper"], keep="first").reset_index(drop=True)
lk["mend"] = (lk["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "sale", "ebitda"]
a = pd.concat([pd.read_parquet(IN + "ccm_annual.parquet", columns=cols),
               pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)],
              ignore_index=True)
a["datadate"] = pd.to_datetime(a["datadate"])
a["both"] = (a["sale"].notna() & a["ebitda"].notna()).astype(int)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
a["prio"] = a["LINKPRIM"].map(prio).fillna(4)
a = a.sort_values(["GVKEY", "datadate", "both", "prio"], ascending=[True, True, False, True])
a = a.drop_duplicates(["GVKEY", "datadate"], keep="first")
a["start"] = a["datadate"].dt.year * 12 + (a["datadate"].dt.month - 1) + 6
eb = a["ebitda"].where(a["ebitda"] != 0)
a["ol"] = (a["sale"] - a["ebitda"]) / eb
a["ol"] = a["ol"].replace([np.inf, -np.inf], np.nan)
a = a[["GVKEY", "start", "ol"]].rename(columns={"GVKEY": "gvkey"})
a["gvkey"] = a["gvkey"].astype("int64")
a = a.sort_values("start")

# ---------- as-of match ----------
valid = lk["gvkey"].notna()
left = lk.loc[valid, ["cusip", "mper", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("mper")
m = pd.merge_asof(left, a, left_on="mper", right_on="start", by="gvkey",
                  direction="backward")
ok = m["start"].notna() & (m["mper"] <= m["start"] + 11)
m["value"] = np.where(ok, m["ol"], np.nan)

out = lk[["cusip", "mper", "mend"]].merge(m[["cusip", "mper", "value"]],
                                          on=["cusip", "mper"], how="left")
res = pd.DataFrame({"cusip": out["cusip"].astype(str),
                    "date": out["mend"].astype("datetime64[ns]"),
                    "value": out["value"].astype("float64")})
res = res.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
