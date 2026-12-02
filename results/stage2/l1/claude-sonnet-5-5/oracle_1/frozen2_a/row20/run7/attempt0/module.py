import pandas as pd
import numpy as np
import os

IN = "/inputs/"
OUT = "/output/"

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "lt", "mib", "pstk", "pstkl",
        "pstkrv", "revt", "sale", "seq", "xt", "dp", "cogs", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
ann = pd.concat([a1, a2], ignore_index=True)
ann["GVKEY"] = ann["GVKEY"].astype("int64")
ann["datadate"] = pd.to_datetime(ann["datadate"])
pri = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["_p"] = ann["LINKPRIM"].map(pri).fillna(9)
ann.loc[ann["sich"] <= 0, "sich"] = np.nan
ann = ann.sort_values(["GVKEY", "datadate", "_p"])
num = ["at", "ceq", "lt", "mib", "pstk", "pstkl", "pstkrv", "revt", "sale", "seq",
       "xt", "dp", "cogs", "sich", "sic"]
# first non-missing value per column across duplicate rows (primary links first)
ann = ann.groupby(["GVKEY", "datadate"], as_index=False)[num].first()

# ---------- bank data ----------
b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
bank = pd.concat([b1, b2], ignore_index=True)
bank["GVKEY"] = bank["GVKEY"].astype("int64")
bank["datadate"] = pd.to_datetime(bank["datadate"])
bank = bank.groupby(["GVKEY", "datadate"], as_index=False).first()
bank = bank.rename(columns={"dp": "dp_b"})
ann = ann.merge(bank, on=["GVKEY", "datadate"], how="left")

# ---------- profitability ----------
sic = ann["sich"].fillna(ann["sic"])
fin = (sic >= 6000) & (sic <= 6999)

# nonfinancial
at = ann["at"].where(ann["at"] > 0)
prof_nf = (ann["sale"] - ann["cogs"]) / at

# financial
rev = ann["sale"].fillna(ann["revt"])
exp_ = ann["xt"]
dp = ann["dp"]
use_a = rev.notna() & exp_.notna()
rev_f = rev.where(use_a, ann["tcor"])
exp_f = exp_.where(use_a, ann["tcoe"])
dp_f = dp.fillna(ann["dp_b"])
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
seq = ann["seq"]
seq = seq.fillna(ann["ceq"] + ann["pstk"].fillna(0.0))
seq = seq.fillna(ann["at"] - ann["lt"] - ann["mib"].fillna(0.0))
eq = (seq - pref)
eq = eq.where(eq > 0)
prof_f = (rev_f - exp_f + dp_f) / eq

ann["value"] = np.where(fin, prof_f, prof_nf)
ann["value"] = ann["value"].replace([np.inf, -np.inf], np.nan)
ann["midx"] = ann["datadate"].dt.year * 12 + ann["datadate"].dt.month
ann["first_use"] = ann["midx"] + 6
ann["last_use"] = ann["midx"] + 17
acc = ann[["GVKEY", "first_use", "last_use", "value"]].sort_values("first_use")

# ---------- bond panel ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["oidx"] = d.dt.year * 12 + d.dt.month
link = link.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

has = link["gvkey"].notna()
sub = link.loc[has, ["cusip", "date", "gvkey", "oidx"]].copy()
sub["GVKEY"] = sub["gvkey"].astype("int64")
sub["rid"] = sub.index
sub = sub.sort_values("oidx")
m = pd.merge_asof(sub, acc, left_on="oidx", right_on="first_use", by="GVKEY",
                  direction="backward")
m.loc[m["oidx"] > m["last_use"], "value"] = np.nan
m = m.set_index("rid")

link["value"] = np.nan
link.loc[m.index, "value"] = m["value"].values
res = link[["cusip", "date", "value"]].copy()
res["value"] = res["value"].astype("float64")

os.makedirs(OUT, exist_ok=True)
res.to_parquet(OUT + "result.parquet", index=False)
