import pandas as pd, numpy as np
import os

I = "/inputs/"
def rd(f, cols=None):
    return pd.read_parquet(I + f, columns=cols)

acols = ["GVKEY","LINKPRIM","datadate","fyear","at","ceq","cogs","dp","pstk","pstkl","pstkrv",
         "sale","revt","seq","xt","sich","sic"]
a1 = rd("ccm_annual.parquet", acols)
a1["pri_src"] = 0
a2 = rd("ccm_annual_d1.parquet", acols)
a2["pri_src"] = 1
A = pd.concat([a1, a2], ignore_index=True)
pmap = {"P": 0, "C": 1, "J": 2, "N": 3}
A["pri"] = A["LINKPRIM"].map(pmap).fillna(4)
A = A.sort_values(["GVKEY", "datadate", "pri_src", "pri"], kind="mergesort")
num = ["fyear","at","ceq","cogs","dp","pstk","pstkl","pstkrv","sale","revt","seq","xt","sich","sic"]
A = A.groupby(["GVKEY", "datadate"], as_index=False, sort=False)[num].first()

# bank dp fallback
b = pd.concat([rd("ccm_bank.parquet", ["GVKEY","datadate","dp"]),
               rd("ccm_bank_d1.parquet", ["GVKEY","datadate","dp"])], ignore_index=True)
b = b.groupby(["GVKEY","datadate"], as_index=False)["dp"].first().rename(columns={"dp": "dp_bank"})
A = A.merge(b, on=["GVKEY","datadate"], how="left")

sic = A["sich"].where(A["sich"].notna() & (A["sich"] > 0), A["sic"].astype(float))
fin = (sic >= 6000) & (sic <= 6999)

sales = A["sale"].where(A["sale"].notna(), A["revt"])
# nonfinancial
at = A["at"].where(A["at"] > 0)
p_nf = (sales - A["cogs"]) / at
# financial
pref = A["pstkrv"].where(A["pstkrv"].notna(), A["pstkl"])
pref = pref.where(pref.notna(), A["pstk"]).fillna(0.0)
eq = (A["seq"] - pref).where(A["seq"].notna(), A["ceq"])
eq = eq.where(eq > 0)
dep = A["dp"].where(A["dp"].notna(), A["dp_bank"])
p_f = (sales - A["xt"] + dep) / eq
A["prof"] = np.where(fin, p_f, p_nf)
A["prof"] = A["prof"].replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(A["datadate"])
A["dd"] = dd
A["mi"] = dd.dt.year * 12 + dd.dt.month - 1

# one record per gvkey, fyear (latest datadate)
F = A.sort_values(["GVKEY", "fyear", "dd"]).drop_duplicates(["GVKEY", "fyear"], keep="last")
prev = F[["GVKEY", "fyear", "prof"]].copy()
prev["fyear"] = prev["fyear"] + 5
prev = prev.rename(columns={"prof": "prof_l5"})
F = F.merge(prev, on=["GVKEY", "fyear"], how="left")
F["chg"] = F["prof"] - F["prof_l5"]

# expand to usable months
parts = []
base = F[["GVKEY", "mi", "dd", "chg"]]
for k in range(12):
    t = base.copy()
    t["t"] = t["mi"] + 6 + k
    parts.append(t)
E = pd.concat(parts, ignore_index=True)
E = E.sort_values(["GVKEY", "t", "dd"]).drop_duplicates(["GVKEY", "t"], keep="last")
E = E[["GVKEY", "t", "chg"]]

L = rd("link.parquet", ["cusip", "date", "gvkey"])
L["cusip"] = L["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(L["date"])
L["date"] = d + pd.offsets.MonthEnd(0)
L["t"] = d.dt.year * 12 + d.dt.month - 1
L["GVKEY"] = L["gvkey"].astype("Int64")
L = L.drop_duplicates(["cusip", "date"])
L["GVKEY"] = L["GVKEY"].astype("float64")
E["GVKEY"] = E["GVKEY"].astype("float64")
R = L.merge(E, on=["GVKEY", "t"], how="left")
out = pd.DataFrame({"cusip": R["cusip"].astype(str),
                    "date": pd.to_datetime(R["date"]).astype("datetime64[ns]"),
                    "value": R["chg"].astype("float64")})
out = out.drop_duplicates(["cusip", "date"])
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
