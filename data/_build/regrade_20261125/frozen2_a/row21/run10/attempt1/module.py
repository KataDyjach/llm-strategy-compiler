import os
import numpy as np
import pandas as pd

INP = "/inputs/"

# ---------- annual accounts ----------
acols = ["GVKEY", "LINKPRIM", "datadate", "fyear", "at", "cogs", "dp", "pstk", "pstkl",
         "pstkrv", "revt", "sale", "seq", "ceq", "xt", "sich", "sic"]
a1 = pd.read_parquet(INP + "ccm_annual.parquet", columns=acols)
a2 = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=acols)
a1["src"] = 0
a2["src"] = 1
ann = pd.concat([a1, a2], ignore_index=True)
ann["lp"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = ann.sort_values(["GVKEY", "datadate", "src", "lp"], kind="mergesort")
vals = ["fyear", "at", "cogs", "dp", "pstk", "pstkl", "pstkrv", "revt", "sale", "seq",
        "ceq", "xt", "sich", "sic"]
ann = ann.groupby(["GVKEY", "datadate"], as_index=False, sort=False)[vals].first()

bcols = ["GVKEY", "datadate", "dp", "tcoe", "tcor"]
bk = pd.concat([pd.read_parquet(INP + "ccm_bank.parquet", columns=bcols),
                pd.read_parquet(INP + "ccm_bank_d1.parquet", columns=bcols)], ignore_index=True)
bk = bk.groupby(["GVKEY", "datadate"], as_index=False, sort=False).first()
bk = bk.rename(columns={"dp": "dp_b"})
ann = ann.merge(bk, on=["GVKEY", "datadate"], how="left")

# classification
sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
fin = (sic >= 6000) & (sic <= 6999)

# nonfinancial
at = ann["at"]
prof_nf = (ann["sale"] - ann["cogs"]) / at.where(at > 0)

# financial
sale_f = ann["sale"].fillna(ann["revt"]).fillna(ann["tcor"])
xt_f = ann["xt"].fillna(ann["tcoe"])
dp_f = ann["dp"].fillna(ann["dp_b"])
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = (ann["seq"] - pref).where(ann["seq"].notna(), ann["ceq"])
prof_f = (sale_f - xt_f + dp_f) / eq.where(eq > 0)

ann["prof"] = np.where(fin, prof_f, prof_nf)
ann["prof"] = ann["prof"].replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(ann["datadate"])
ann["mi"] = (dd.dt.year.astype("int64") * 12 + dd.dt.month.astype("int64") - 1)
ann["dd"] = dd
ann["fyear"] = ann["fyear"].astype("int64")
ann = ann.sort_values(["GVKEY", "fyear", "dd"]).drop_duplicates(["GVKEY", "fyear"], keep="last")

prev = ann[["GVKEY", "fyear", "prof"]].copy()
prev["fyear"] = prev["fyear"] + 5
prev = prev.rename(columns={"prof": "prof_l5"})
ann = ann.merge(prev, on=["GVKEY", "fyear"], how="left")
ann["chg"] = ann["prof"] - ann["prof_l5"]
ann["start"] = (ann["mi"] + 6).astype("int64")
ann["GVKEY"] = ann["GVKEY"].astype("int64")
right = ann[["GVKEY", "start", "chg"]].sort_values("start").reset_index(drop=True)

# ---------- bond panel ----------
lk = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(lk["date"])
lk["date"] = d.dt.to_period("M").dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
lk["mi"] = (d.dt.year.astype("int64") * 12 + d.dt.month.astype("int64") - 1)
lk = lk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = lk["gvkey"].notna()
left = lk.loc[has, ["cusip", "date", "mi", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left["mi"] = left["mi"].astype("int64")
left = left.sort_values("mi").reset_index(drop=True)
m = pd.merge_asof(left, right, left_on="mi", right_on="start", left_by="gvkey",
                  right_by="GVKEY", direction="backward")
ok = (m["mi"] < m["start"] + 12) & m["start"].notna()
m["value"] = np.where(ok, m["chg"], np.nan).astype("float64")

out = lk[["cusip", "date"]].merge(m[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64").replace([np.inf, -np.inf], np.nan)

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
