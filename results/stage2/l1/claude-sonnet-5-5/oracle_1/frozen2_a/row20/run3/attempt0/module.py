import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

# ---------- bond-month keys with issuer link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["obs_m"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
link["date"] = link["date"] + pd.offsets.MonthEnd(0)   # month-end of the row's calendar month
link = link.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

# ---------- annual accounts ----------
cols = ["GVKEY", "datadate", "at", "cogs", "dp", "pstk", "pstkl", "pstkrv",
        "revt", "sale", "seq", "ceq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols + ["LINKPRIM"])
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["LINKPRIM"])
ann = pd.concat([a1, a2], ignore_index=True)
ann["GVKEY"] = ann["GVKEY"].astype("int64")
ann["datadate"] = pd.to_datetime(ann["datadate"])
ann["sich"] = ann["sich"].where(ann["sich"] > 0)

num = ["at", "cogs", "dp", "pstk", "pstkl", "pstkrv", "revt", "sale", "seq",
       "ceq", "xt", "sich", "sic"]
ann["_nn"] = ann[num].notna().sum(axis=1)
ann["_p"] = ann["LINKPRIM"].isin(["P", "C"]).astype(int)
ann = ann.sort_values(["GVKEY", "datadate", "_nn", "_p"], ascending=[True, True, False, False])
# one record per firm-year: best row first, gaps filled from the other duplicate rows
ann = ann.groupby(["GVKEY", "datadate"], as_index=False)[num].first()

# bank file: depreciation fallback
b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp"])
bank = pd.concat([b1, b2], ignore_index=True).rename(columns={"dp": "dp_b"})
bank["datadate"] = pd.to_datetime(bank["datadate"])
bank = bank.groupby(["GVKEY", "datadate"], as_index=False)["dp_b"].first()
ann = ann.merge(bank, on=["GVKEY", "datadate"], how="left")
ann["dp"] = ann["dp"].fillna(ann["dp_b"])

# ---------- profitability per fiscal year ----------
sic = ann["sich"].fillna(ann["sic"])
fin = (sic >= 6000) & (sic <= 6999)

at = ann["at"].where(ann["at"] > 0)
nonfin_val = (ann["sale"] - ann["cogs"]) / at

pref = ann["pstkrv"].fillna(ann["pstk"]).fillna(ann["pstkl"]).fillna(0.0)
eq = (ann["seq"] - pref).where(ann["seq"].notna(), ann["ceq"])
eq = eq.where(eq > 0)
sales_f = ann["sale"].fillna(ann["revt"])
fin_val = (sales_f - ann["xt"] + ann["dp"]) / eq

ann["val"] = np.where(fin, fin_val, nonfin_val)
ann["val"] = ann["val"].replace([np.inf, -np.inf], np.nan)

# usability window: first usable month = fiscal year-end month + 6; 12 months inclusive
ann["start_m"] = ann["datadate"].dt.year * 12 + ann["datadate"].dt.month - 1 + 6
ann["end_m"] = ann["start_m"] + 11
rec = ann[["GVKEY", "start_m", "end_m", "val"]].sort_values(["start_m", "GVKEY"]).reset_index(drop=True)
rec = rec.rename(columns={"GVKEY": "gvkey"})

# ---------- attach latest eligible record ----------
lk = link[link["gvkey"].notna()].copy()
lk["gvkey"] = lk["gvkey"].astype("int64")
lk = lk.sort_values(["obs_m", "gvkey"])
m = pd.merge_asof(lk, rec, left_on="obs_m", right_on="start_m", by="gvkey",
                  direction="backward", allow_exact_matches=True)
m["value"] = np.where(m["obs_m"] <= m["end_m"], m["val"], np.nan)

res = link[["cusip", "date"]].merge(
    m[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
res["value"] = res["value"].astype("float64")
res = res.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
res[["cusip", "date", "value"]].to_parquet(OUT, index=False)
