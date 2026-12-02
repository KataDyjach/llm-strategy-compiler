import numpy as np
import pandas as pd
import os

IN = "/inputs/"

# ---------------- link ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["date"] = link["date"].dt.to_period("M").dt.to_timestamp("M")
link = link.drop_duplicates(["cusip", "date"])
link["obs"] = (link["date"].dt.year.astype("int64") * 12
               + link["date"].dt.month.astype("int64") - 1)

# ---------------- annual ----------------
acols = ["GVKEY", "LINKPRIM", "datadate", "at", "cogs", "dp", "pstk", "pstkl", "pstkrv",
         "sale", "seq", "ceq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols)
ann = pd.concat([a1, a2], ignore_index=True)
ann = ann.rename(columns={"GVKEY": "gvkey"})
ann["gvkey"] = ann["gvkey"].astype("int64")

b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
bank = pd.concat([b1, b2], ignore_index=True).rename(columns={"GVKEY": "gvkey", "dp": "dp_b"})
bank["gvkey"] = bank["gvkey"].astype("int64")
bank["nn"] = bank[["dp_b", "tcoe", "tcor"]].notna().sum(axis=1)
bank = bank.sort_values(["gvkey", "datadate", "nn"], ascending=[True, True, False])
bank = bank.drop_duplicates(["gvkey", "datadate"]).drop(columns="nn")

# choose best row per gvkey/datadate
key = ["at", "cogs", "sale", "seq", "xt", "dp", "ceq"]
ann["nn"] = ann[key].notna().sum(axis=1)
ann["prim"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = ann.sort_values(["gvkey", "datadate", "nn", "prim"], ascending=[True, True, False, True])
ann = ann.drop_duplicates(["gvkey", "datadate"])
ann = ann.merge(bank, on=["gvkey", "datadate"], how="left")

# financial flag
sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
fin = (sic >= 6000) & (sic < 7000)

# nonfinancial
at_ = ann["at"].where(ann["at"] > 0)
prof_nf = (ann["sale"] - ann["cogs"]) / at_

# financial
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = ann["seq"].fillna(ann["ceq"] + ann["pstk"].fillna(0.0))
eq = eq - pref
eq = eq.where(eq > 0)
rev = ann["sale"]
exp_ = ann["xt"]
use_b = rev.isna() | exp_.isna()
bank_ok = use_b & ann["tcor"].notna() & ann["tcoe"].notna()
rev = rev.where(~bank_ok, ann["tcor"])
exp_ = exp_.where(~bank_ok, ann["tcoe"])
dp = ann["dp"].fillna(ann["dp_b"])
prof_f = (rev - exp_ + dp) / eq

ann["prof"] = np.where(fin, prof_f, prof_nf)
ann["prof"] = ann["prof"].replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(ann["datadate"])
ann["first"] = (dd.dt.year.astype("int64") * 12 + dd.dt.month.astype("int64") - 1 + 6)
rec = ann[["gvkey", "first", "prof"]].copy()
rec["first"] = rec["first"].astype("int64")
rec["gvkey"] = rec["gvkey"].astype("int64")
rec = rec.drop_duplicates(["gvkey", "first"], keep="last")
rec = rec.sort_values("first")

# ---------------- match ----------------
L = link.dropna(subset=["gvkey"]).copy()
L["gvkey"] = L["gvkey"].astype("int64")
L["obs"] = L["obs"].astype("int64")
L = L.sort_values("obs")
m = pd.merge_asof(L, rec, left_on="obs", right_on="first", by="gvkey", direction="backward")
m.loc[(m["obs"] - m["first"]) > 11, "prof"] = np.nan

out = link[["cusip", "date"]].merge(m[["cusip", "date", "prof"]], on=["cusip", "date"], how="left")
out = out.rename(columns={"prof": "value"})
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"])
out["date"] = out["date"].astype("datetime64[ns]")

os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
