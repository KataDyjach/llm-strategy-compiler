import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------------- annual accounts ----------------
acols = ["GVKEY", "LINKPRIM", "LINKDT", "LINKENDDT", "datadate", "fyear", "at", "cogs",
         "dp", "lt", "mib", "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "ceq",
         "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols)
ann = pd.concat([a1, a2], ignore_index=True)
ann["datadate"] = pd.to_datetime(ann["datadate"])

# link-quality ordering for duplicate rows
ld = pd.to_datetime(ann["LINKDT"], errors="coerce")
le = ann["LINKENDDT"].where(ann["LINKENDDT"] != "E")
le = pd.to_datetime(le, errors="coerce")
valid = (ld.isna() | (ld <= ann["datadate"])) & (le.isna() | (le >= ann["datadate"]))
ann["_valid"] = (~valid).astype(int)
ann["_prim"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = ann.sort_values(["GVKEY", "datadate", "_valid", "_prim"], kind="mergesort")
vals = ["at", "cogs", "dp", "lt", "mib", "pstk", "pstkl", "pstkrv", "revt", "sale",
        "seq", "ceq", "xt", "sich", "sic"]
ann = ann.groupby(["GVKEY", "datadate"], as_index=False)[vals].first()  # first non-null each

# bank items
b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
bank = pd.concat([b1, b2], ignore_index=True)
bank["datadate"] = pd.to_datetime(bank["datadate"])
bank = bank.groupby(["GVKEY", "datadate"], as_index=False).first()
bank = bank.rename(columns={"dp": "dp_b"})
ann = ann.merge(bank, on=["GVKEY", "datadate"], how="left")

# ---------------- profitability per annual record ----------------
sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
fin = (sic >= 6000) & (sic < 7000)

# nonfinancial
at = ann["at"].where(ann["at"] > 0)
sales_nf = ann["sale"].fillna(ann["revt"])
prof_nf = (sales_nf - ann["cogs"]) / at

# financial
rev = ann["sale"].fillna(ann["revt"]).fillna(ann["tcor"])
exp = ann["xt"].fillna(ann["tcoe"])
dep = ann["dp"].fillna(ann["dp_b"])
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
se = ann["seq"]
se = se.fillna(ann["ceq"] + ann["pstk"])
se = se.fillna(ann["at"] - ann["lt"] - ann["mib"])
eq = (se - pref)
eq = eq.where(eq > 0)
prof_f = (rev - exp + dep) / eq

ann["prof"] = np.where(fin, prof_f, prof_nf)
ann["prof"] = ann["prof"].replace([np.inf, -np.inf], np.nan)
ann["dmonth"] = ann["datadate"].dt.to_period("M")
ann = ann.drop_duplicates(["GVKEY", "dmonth"], keep="last")
amap = ann.set_index(["GVKEY", "dmonth"])["prof"]

# ---------------- bond-months ----------------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"])
lk["month"] = lk["date"].dt.to_period("M")
lk = lk.drop_duplicates(["cusip", "month"], keep="first").reset_index(drop=True)
lk["gvkey"] = lk["gvkey"].astype("Int64")

n = len(lk)
value = np.full(n, np.nan)
found = np.zeros(n, dtype=bool)
has_g = lk["gvkey"].notna().values
g = lk["gvkey"].fillna(-1).astype("int64").values
m = lk["month"]

# latest datadate month eligible: obs month - k, k = 6..17 (smallest k = newest)
for k in range(6, 18):
    idx = pd.MultiIndex.from_arrays([g, (m - k)])
    exists = amap.index.isin(idx) if False else None
    sub = pd.DataFrame({"GVKEY": g, "dmonth": (m - k).values})
    r = sub.merge(ann[["GVKEY", "dmonth", "prof"]], on=["GVKEY", "dmonth"], how="left", indicator=True)
    ex = (r["_merge"].values == "both") & has_g & ~found
    value[ex] = r["prof"].values[ex]
    found |= ex

out = pd.DataFrame({
    "cusip": lk["cusip"].astype(str),
    "date": (lk["month"].dt.to_timestamp() + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
    "value": value.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
