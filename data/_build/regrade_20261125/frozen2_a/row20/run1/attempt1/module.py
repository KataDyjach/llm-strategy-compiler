import os
import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

# ---------------- bond-month keys with link ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mend"] = link["date"] + pd.offsets.MonthEnd(0)
link = link.drop_duplicates(["cusip", "mend"], keep="first")
link["mnum"] = (link["mend"].dt.year.astype("int64") * 12
                + link["mend"].dt.month.astype("int64")).astype("int64")

# ---------------- annual accounts ----------------
acols = ["GVKEY", "datadate", "at", "cogs", "dp", "pstk", "pstkl", "pstkrv",
         "revt", "sale", "seq", "ceq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols + ["LINKPRIM"])
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols + ["LINKPRIM"])
ann = pd.concat([a1, a2], ignore_index=True)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["_p"] = ann["LINKPRIM"].map(prio).fillna(9)
ann = ann.sort_values(["GVKEY", "datadate", "_p"], kind="mergesort")
# consolidate duplicate rows: first non-missing value per item, preferred link first
ann = ann.drop(columns=["LINKPRIM", "_p"]).groupby(["GVKEY", "datadate"], as_index=False).first()

# bank accounts
b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
bank = pd.concat([b1, b2], ignore_index=True)
bank = bank.groupby(["GVKEY", "datadate"], as_index=False).first()
bank = bank.rename(columns={"dp": "dp_b"})

d = ann.merge(bank, on=["GVKEY", "datadate"], how="outer")

sic = d["sich"].where(d["sich"] > 0)
sic = sic.fillna(d["sic"].where(d["sic"] > 0))
fin = (sic >= 6000) & (sic < 7000)
fin = fin | (d["sic"].isna() & d["tcor"].notna())

# nonfinancial
nf = (d["sale"] - d["cogs"]) / d["at"].where(d["at"] > 0)

# financial
sales = d["sale"].fillna(d["revt"]).fillna(d["tcor"])
exp = d["xt"].fillna(d["tcoe"])
dep = d["dp"].fillna(d["dp_b"])
pref = d["pstkrv"].fillna(d["pstkl"]).fillna(d["pstk"]).fillna(0.0)
eq = (d["seq"] - pref).fillna(d["ceq"])
eq = eq.where(eq > 0)
fv = (sales - exp + dep) / eq

d["val"] = np.where(fin, fv, nf)
d["val"] = d["val"].replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(d["datadate"])
d["avail"] = (dd.dt.year.astype("int64") * 12 + dd.dt.month.astype("int64") + 6)
d["expire"] = d["avail"] + 11  # twelve calendar months counting the first usable month
rec = d[["GVKEY", "avail", "expire", "val"]].dropna(subset=["avail"]).copy()
rec["GVKEY"] = rec["GVKEY"].astype("int64")
rec["avail"] = rec["avail"].astype("int64")
rec["expire"] = rec["expire"].astype("int64")
rec = rec.sort_values("avail", kind="mergesort").reset_index(drop=True)

# ---------------- match ----------------
L = link.dropna(subset=["gvkey"]).copy()
L["gvkey"] = L["gvkey"].astype("int64")
L["mnum"] = L["mnum"].astype("int64")
L = L.sort_values("mnum", kind="mergesort").reset_index(drop=True)
m = pd.merge_asof(L, rec, left_on="mnum", right_on="avail",
                  left_by="gvkey", right_by="GVKEY", direction="backward")
ok = m["mnum"] <= m["expire"]
m["value"] = m["val"].where(ok)

res = link[["cusip", "mend"]].merge(m[["cusip", "mend", "value"]],
                                    on=["cusip", "mend"], how="left")
res = res.rename(columns={"mend": "date"})
res["value"] = res["value"].astype("float64")
res["date"] = res["date"].astype("datetime64[ns]")
res = res.drop_duplicates(["cusip", "date"])

os.makedirs("/output", exist_ok=True)
res[["cusip", "date", "value"]].to_parquet(OUT, index=False)
