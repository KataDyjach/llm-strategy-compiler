import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- links ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = link["date"] + pd.offsets.MonthEnd(0)
link["p"] = link["me"].dt.year * 12 + link["me"].dt.month

# ---------- annual accounts ----------
acols = ["GVKEY", "LINKPRIM", "datadate", "fyear", "at", "ceq", "cogs", "dp",
         "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols)
ann = pd.concat([a1, a2], ignore_index=True)
ann["pr"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = ann.sort_values(["GVKEY", "datadate", "pr"], kind="mergesort")
vals = [c for c in acols if c not in ("GVKEY", "datadate", "LINKPRIM")]
# coalesce duplicate rows (priority order, first non-missing)
ann = ann.groupby(["GVKEY", "datadate"], as_index=False)[vals].first()

bk = pd.concat([pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp"]),
                pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp"])],
               ignore_index=True)
bk = bk.groupby(["GVKEY", "datadate"], as_index=False)["dp"].first().rename(columns={"dp": "dp_b"})
ann = ann.merge(bk, on=["GVKEY", "datadate"], how="left")
ann["dp"] = ann["dp"].fillna(ann["dp_b"])

sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
fin = (sic >= 6000) & (sic <= 6999)

pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = ann["seq"] - pref
eq = eq.where(ann["seq"].notna(), ann["ceq"])
sales_f = ann["sale"].fillna(ann["revt"])

prof_nf = (ann["sale"] - ann["cogs"]) / ann["at"].where(ann["at"] > 0)
prof_f = (sales_f - ann["xt"] + ann["dp"]) / eq.where(eq > 0)
ann["prof"] = np.where(fin, prof_f, prof_nf)
ann["prof"] = ann["prof"].replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(ann["datadate"])
ann["mi"] = dd.dt.year * 12 + dd.dt.month
ann = ann.sort_values(["GVKEY", "fyear", "mi"]).drop_duplicates(["GVKEY", "fyear"], keep="last")

lag = ann[["GVKEY", "fyear", "prof"]].copy()
lag["fyear"] = lag["fyear"] + 5
lag = lag.rename(columns={"prof": "prof_l"})
ann = ann.merge(lag, on=["GVKEY", "fyear"], how="left")
ann["dprof"] = ann["prof"] - ann["prof_l"]
ann["avail"] = ann["mi"] + 6

# ---------- map to bond-months ----------
res = link[["cusip", "date", "me", "p", "gvkey"]].copy()
has = res["gvkey"].notna()
left = res.loc[has, ["p", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left["idx"] = left.index
left = left.sort_values("p")
right = ann[["GVKEY", "avail", "dprof"]].rename(columns={"GVKEY": "gvkey"}).sort_values("avail")
m = pd.merge_asof(left, right, left_on="p", right_on="avail", by="gvkey", direction="backward")
m.loc[m["p"] > m["avail"] + 11, "dprof"] = np.nan
m = m.set_index("idx")
res["value"] = np.nan
res.loc[m.index, "value"] = m["dprof"].astype("float64").values

out = pd.DataFrame({"cusip": res["cusip"].astype(str),
                    "date": res["me"].astype("datetime64[ns]"),
                    "value": res["value"].astype("float64")})
out = out.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
