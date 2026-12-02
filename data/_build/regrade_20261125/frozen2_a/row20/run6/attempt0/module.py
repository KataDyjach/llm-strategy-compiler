import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["om"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
link["date"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

# ---------- annual accounts ----------
acols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "cogs", "dp", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols)  # CAD; ratios are currency-free
ann = pd.concat([a1, a2], ignore_index=True)
ann["pri"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = ann.sort_values(["GVKEY", "datadate", "pri"], kind="mergesort")
vals = ["at", "ceq", "cogs", "dp", "lt", "mib", "pstk", "pstkl", "pstkrv", "revt",
        "sale", "seq", "xt", "sich", "sic"]
ann = ann.groupby(["GVKEY", "datadate"], as_index=False)[vals].first()  # first non-null per column

b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
bank = pd.concat([b1, b2], ignore_index=True)
bank = bank.groupby(["GVKEY", "datadate"], as_index=False).first()
bank = bank.rename(columns={"dp": "dp_b"})
ann = ann.merge(bank, on=["GVKEY", "datadate"], how="left")

# financial flag
sic = ann["sich"].where(ann["sich"].fillna(0) > 0, ann["sic"].astype(float))
fin = (sic >= 6000) & (sic < 7000)

# nonfinancial
sales = ann["sale"].fillna(ann["revt"])
nf = (sales - ann["cogs"]) / ann["at"].where(ann["at"] > 0)

# financial
rev_f = ann["sale"].fillna(ann["revt"]).fillna(ann["tcor"])
exp_f = ann["xt"].fillna(ann["tcoe"])
dp_f = ann["dp"].fillna(ann["dp_b"])
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = ann["seq"] - pref
eq = eq.fillna(ann["ceq"])
eq = eq.fillna(ann["at"] - ann["lt"] - ann["mib"].fillna(0.0) - pref)
fp = (rev_f - exp_f + dp_f) / eq.where(eq > 0)

ann["prof"] = np.where(fin, fp, nf)
ann["prof"] = ann["prof"].replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(ann["datadate"])
ann["am"] = dd.dt.year * 12 + dd.dt.month - 1 + 6  # first usable month
ann = ann[["GVKEY", "am", "prof"]].dropna(subset=["am"])
# one record per gvkey/am (latest kept)
ann = ann.sort_values(["GVKEY", "am"]).drop_duplicates(["GVKEY", "am"], keep="last")
ann["am_key"] = ann["am"]
ann = ann.sort_values("am").reset_index(drop=True)

# ---------- as-of match ----------
L = link.dropna(subset=["gvkey"]).copy()
L["gvkey"] = L["gvkey"].astype("int64")
L = L.sort_values("om").reset_index(drop=True)
m = pd.merge_asof(L, ann.rename(columns={"GVKEY": "gvkey"}), left_on="om", right_on="am",
                  by="gvkey", direction="backward")
ok = m["am_key"].notna() & (m["om"] <= m["am_key"] + 11)
m["value"] = np.where(ok, m["prof"], np.nan)
m = m[["cusip", "date", "value"]]

out = link[["cusip", "date"]].merge(m, on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
