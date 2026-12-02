import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond-month keys ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"]).dt.to_period("M")
link["mi"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["date_out"] = (d.dt.to_timestamp() + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")

# ---------- annual accounts ----------
acols = ["GVKEY", "LINKPRIM", "datadate", "at", "cogs", "dp", "revt", "sale", "seq", "ceq",
         "pstk", "pstkl", "pstkrv", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols)
ann = pd.concat([a1, a2], ignore_index=True)
ann["pr"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann["nn"] = ann[["at", "cogs", "sale", "revt", "seq", "ceq", "xt", "dp"]].notna().sum(axis=1)
ann = ann.sort_values(["GVKEY", "datadate", "nn", "pr"], ascending=[True, True, False, True])
ann = ann.drop(columns=["LINKPRIM", "pr", "nn"])
ann = ann.groupby(["GVKEY", "datadate"], as_index=False).first()  # first non-null per column

b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
bank = pd.concat([b1, b2], ignore_index=True).groupby(["GVKEY", "datadate"], as_index=False).first()
bank = bank.rename(columns={"dp": "dp_b"})
ann = ann.merge(bank, on=["GVKEY", "datadate"], how="left")

# ---------- profitability ----------
sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
fin = (sic >= 6000) & (sic <= 6999)

at = ann["at"].where(ann["at"] > 0)
nonfin_val = (ann["sale"] - ann["cogs"]) / at

sales = ann["sale"].fillna(ann["revt"]).fillna(ann["tcor"])
exp_ = ann["xt"].fillna(ann["tcoe"])
dep = ann["dp"].fillna(ann["dp_b"])
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = (ann["seq"] - pref).where(ann["seq"].notna(), ann["ceq"])
eq = eq.where(eq > 0)
fin_val = (sales - exp_ + dep) / eq

ann["prof"] = np.where(fin, fin_val, nonfin_val)
ann["prof"] = ann["prof"].replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(ann["datadate"]).dt.to_period("M")
ann["umi"] = (dd.dt.year * 12 + dd.dt.month - 1 + 6).astype("int64")
ann = ann[["GVKEY", "umi", "prof"]].sort_values("umi")

# ---------- as-of match ----------
L = link[link["gvkey"].notna()].copy()
L["gvkey"] = L["gvkey"].astype("int64")
L = L.sort_values("mi")
m = pd.merge_asof(L, ann.rename(columns={"GVKEY": "gvkey"}), left_on="mi", right_on="umi",
                  by="gvkey", direction="backward")
m.loc[(m["mi"] - m["umi"]) > 11, "prof"] = np.nan
m.loc[m["umi"].isna(), "prof"] = np.nan

res = link[["cusip", "date_out"]].copy()
res["value"] = np.nan
res = res.merge(
    m[["cusip", "date_out", "prof"]].drop_duplicates(["cusip", "date_out"]),
    on=["cusip", "date_out"], how="left")
res["value"] = res["prof"].astype("float64")
res = res.rename(columns={"date_out": "date"})[["cusip", "date", "value"]]
res = res.drop_duplicates(["cusip", "date"])
res["date"] = res["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
