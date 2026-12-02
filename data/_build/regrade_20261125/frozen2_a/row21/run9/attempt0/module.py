import numpy as np
import pandas as pd

IN = "/inputs/"

def month_idx(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "fyear", "at", "cogs", "dp", "revt", "sale",
        "seq", "ceq", "pstk", "pstkl", "pstkrv", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
A = pd.concat([a1, a2], ignore_index=True)
A["GVKEY"] = A["GVKEY"].astype("int64")

key_items = ["sale", "revt", "cogs", "at", "xt", "dp", "seq", "ceq"]
A["nn"] = A[key_items].notna().sum(axis=1)
A["prank"] = A["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
A = A.sort_values(["GVKEY", "datadate", "nn", "prank"], ascending=[True, True, False, True])
A = A.drop_duplicates(["GVKEY", "datadate"], keep="first").copy()

# bank data
b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp", "tcoe"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp", "tcoe"])
B = pd.concat([b1, b2], ignore_index=True)
B["GVKEY"] = B["GVKEY"].astype("int64")
B = B.drop_duplicates(["GVKEY", "datadate"]).rename(columns={"dp": "dp_b", "tcoe": "tcoe_b"})
A = A.merge(B, on=["GVKEY", "datadate"], how="left")

sic = A["sich"].where(A["sich"].notna(), A["sic"].astype(float))
fin = (sic >= 6000) & (sic <= 6999)

sales = A["sale"].where(A["sale"].notna(), A["revt"])
# nonfinancial
prof_nf = (sales - A["cogs"]) / A["at"].where(A["at"] > 0)
# financial
texp = A["xt"].where(A["xt"].notna(), A["tcoe_b"])
dep = A["dp"].where(A["dp"].notna(), A["dp_b"])
pref = A["pstkrv"].where(A["pstkrv"].notna(), A["pstk"])
pref = pref.where(pref.notna(), A["pstkl"]).fillna(0.0)
eq = (A["seq"] - pref).where(A["seq"].notna(), A["ceq"])
prof_f = (sales - texp + dep) / eq.where(eq > 0)
A["prof"] = np.where(fin, prof_f, prof_nf)
A["prof"] = A["prof"].replace([np.inf, -np.inf], np.nan)

# one record per (GVKEY, fyear): latest datadate
A = A.sort_values(["GVKEY", "fyear", "datadate"]).drop_duplicates(["GVKEY", "fyear"], keep="last")

# lagged profitability exactly five fiscal years earlier
L = A[["GVKEY", "fyear", "prof"]].copy()
L["fyear"] = L["fyear"] + 5
L = L.rename(columns={"prof": "prof_lag"})
A = A.merge(L, on=["GVKEY", "fyear"], how="left")
A["chg"] = A["prof"] - A["prof_lag"]

A["dm"] = month_idx(A["datadate"])
A = A[["GVKEY", "datadate", "dm", "chg"]]

# expand to usable months: dm+6 ... dm+17
parts = []
for k in range(6, 18):
    t = A[["GVKEY", "datadate", "chg"]].copy()
    t["k"] = A["dm"] + k
    parts.append(t)
E = pd.concat(parts, ignore_index=True)
E = E.sort_values(["GVKEY", "k", "datadate"]).drop_duplicates(["GVKEY", "k"], keep="last")
E = E[["GVKEY", "k", "chg"]]

# ---------- link ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(lk["date"])
lk["k"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
lk["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
lk["GVKEY"] = lk["gvkey"].astype("Int64")
has = lk["GVKEY"].notna()
lk["GVKEY"] = lk["GVKEY"].fillna(-1).astype("int64")

out = lk[["cusip", "date", "k", "GVKEY"]].merge(E, on=["GVKEY", "k"], how="left")
out.loc[~has.values if len(out) == len(has) else slice(None), "chg"] = out["chg"]
out.loc[out["GVKEY"] == -1, "chg"] = np.nan
res = out[["cusip", "date", "chg"]].rename(columns={"chg": "value"})
res["value"] = res["value"].astype("float64")
res = res.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
