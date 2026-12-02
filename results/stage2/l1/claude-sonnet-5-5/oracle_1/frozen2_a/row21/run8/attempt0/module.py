import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond-month link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mend"] = link["date"] + pd.offsets.MonthEnd(0)
link = link.drop_duplicates(["cusip", "mend"], keep="first").reset_index(drop=True)
link["midx"] = link["mend"].dt.year * 12 + link["mend"].dt.month

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "fyear", "at", "ceq", "cogs", "dp", "lt", "mib",
        "pstk", "pstkl", "pstkrv", "sale", "revt", "seq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a1["src"] = 0
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
a2["src"] = 1
ann = pd.concat([a1, a2], ignore_index=True)
ann["prank"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = ann.sort_values(["GVKEY", "datadate", "src", "prank"], kind="mergesort")
val_cols = [c for c in cols if c not in ("GVKEY", "datadate", "LINKPRIM")]
ann = ann.groupby(["GVKEY", "datadate"], as_index=False)[val_cols].first()  # first non-null per column

# depreciation fallback from bank files
b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp"])
bank = pd.concat([b1, b2], ignore_index=True).groupby(["GVKEY", "datadate"], as_index=False)["dp"].first()
bank = bank.rename(columns={"dp": "dp_bank"})
ann = ann.merge(bank, on=["GVKEY", "datadate"], how="left")
ann["dp"] = ann["dp"].fillna(ann["dp_bank"])

ann["dd"] = pd.to_datetime(ann["datadate"]) + pd.offsets.MonthEnd(0)
ann["didx"] = ann["dd"].dt.year * 12 + ann["dd"].dt.month

# industry
sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
ann["fin"] = (sic >= 6000) & (sic < 7000)

# profitability
at = ann["at"].where(ann["at"] > 0)
p_nf = (ann["sale"] - ann["cogs"]) / at
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = ann["seq"] - pref
eq = eq.where(ann["seq"].notna(), ann["ceq"])
eq = eq.where(eq.notna(), ann["at"] - ann["lt"] - ann["mib"].fillna(0.0) - pref)
eq = eq.where(eq > 0)
p_f = (ann["sale"] - ann["xt"] + ann["dp"]) / eq
ann["p_nf"] = p_nf.replace([np.inf, -np.inf], np.nan)
ann["p_f"] = p_f.replace([np.inf, -np.inf], np.nan)

# one record per (gvkey, fyear): latest datadate
ann = ann.sort_values(["GVKEY", "fyear", "didx"]).drop_duplicates(["GVKEY", "fyear"], keep="last")

prev = ann[["GVKEY", "fyear", "p_nf", "p_f"]].copy()
prev["fyear"] = prev["fyear"] + 5
prev = prev.rename(columns={"p_nf": "p_nf_prev", "p_f": "p_f_prev"})
ann = ann.merge(prev, on=["GVKEY", "fyear"], how="left")

cur = np.where(ann["fin"], ann["p_f"], ann["p_nf"])
old = np.where(ann["fin"], ann["p_f_prev"], ann["p_nf_prev"])
ann["chg"] = cur - old
ann["start"] = ann["didx"] + 6
ann["end"] = ann["didx"] + 17

rec = ann[["GVKEY", "start", "end", "chg"]].sort_values("start").reset_index(drop=True)
rec["GVKEY"] = rec["GVKEY"].astype("int64")

# ---------- merge to bond months ----------
b = link[link["gvkey"].notna()][["cusip", "mend", "midx", "gvkey"]].copy()
b["gvkey"] = b["gvkey"].astype("int64")
b = b.sort_values("midx").reset_index(drop=True)
m = pd.merge_asof(b, rec, left_on="midx", right_on="start", left_by="gvkey", right_by="GVKEY",
                  direction="backward")
m["value"] = np.where(m["midx"] <= m["end"], m["chg"], np.nan)
m = m[["cusip", "mend", "value"]]

out = link[["cusip", "mend"]].merge(m, on=["cusip", "mend"], how="left")
out = out.rename(columns={"mend": "date"})
out["value"] = out["value"].astype("float64")
out.loc[~np.isfinite(out["value"]), "value"] = np.nan
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
