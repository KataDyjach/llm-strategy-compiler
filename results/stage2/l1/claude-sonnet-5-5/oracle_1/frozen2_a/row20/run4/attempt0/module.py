import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- links ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"]).astype("datetime64[ns]")
lk["tidx"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")
lk["mend"] = (lk["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
lk["gvkey"] = pd.to_numeric(lk["gvkey"], errors="coerce")

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "cogs", "dp", "pstk", "pstkl", "pstkrv",
        "revt", "sale", "seq", "ceq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
ann = pd.concat([a1, a2], ignore_index=True)
ann["gvkey"] = ann["GVKEY"].astype("int64")
ann["datadate"] = pd.to_datetime(ann["datadate"])
ann = ann[ann["datadate"].notna()].copy()

# bank dp fallback
b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp"])
bk = pd.concat([b1, b2], ignore_index=True)
bk["gvkey"] = bk["GVKEY"].astype("int64")
bk["datadate"] = pd.to_datetime(bk["datadate"])
bk = bk.dropna(subset=["dp"]).drop_duplicates(["gvkey", "datadate"])[["gvkey", "datadate", "dp"]]
bk = bk.rename(columns={"dp": "dp_bank"})

# resolve duplicates: most complete row, then link priority
chk = ["at", "cogs", "dp", "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "ceq", "xt"]
ann["score"] = ann[chk].notna().sum(axis=1)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["prio"] = ann["LINKPRIM"].map(prio).fillna(4)
ann = ann.sort_values(["gvkey", "datadate", "score", "prio"],
                      ascending=[True, True, False, True], kind="mergesort")
ann = ann.drop_duplicates(["gvkey", "datadate"], keep="first")
ann = ann.merge(bk, on=["gvkey", "datadate"], how="left")

# ---------- profitability per record ----------
sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
fin = (sic >= 6000) & (sic < 7000)

pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
seq = ann["seq"].fillna(ann["ceq"] + ann["pstk"].fillna(0.0))
eq = seq - pref
sales_f = ann["sale"].fillna(ann["revt"])
dp = ann["dp"].fillna(ann["dp_bank"])

num_f = sales_f - ann["xt"] + dp
val_f = num_f / eq.where(eq > 0)
val_n = (ann["sale"] - ann["cogs"]) / ann["at"].where(ann["at"] > 0)
ann["prof"] = np.where(fin, val_f, val_n)
ann["prof"] = ann["prof"].replace([np.inf, -np.inf], np.nan)

# usable month: month index of datadate + 6, valid for 12 months
ann["m0"] = (ann["datadate"].dt.year * 12 + ann["datadate"].dt.month - 1 + 6).astype("int64")
rec = ann[["gvkey", "m0", "datadate", "prof"]].sort_values("m0", kind="mergesort")
# for equal m0 within gvkey keep latest datadate
rec = rec.sort_values(["m0", "datadate"], kind="mergesort")

# ---------- as-of join ----------
has = lk["gvkey"].notna()
q = lk.loc[has, ["cusip", "mend", "tidx", "gvkey"]].copy()
q["gvkey"] = q["gvkey"].astype("int64")
q = q.sort_values("tidx", kind="mergesort")
m = pd.merge_asof(q, rec.rename(columns={"m0": "tidx"}), on="tidx", by="gvkey",
                  direction="backward")
m["tidx_rec"] = np.nan
# eligibility window check: need m0 of the matched record
m = m.merge(ann[["gvkey", "datadate", "m0"]], on=["gvkey", "datadate"], how="left")
ok = m["m0"].notna() & (m["tidx"] <= m["m0"] + 11)
m["value"] = np.where(ok, m["prof"], np.nan)

res = lk[["cusip", "mend"]].merge(
    m[["cusip", "mend", "value"]].drop_duplicates(["cusip", "mend"]),
    on=["cusip", "mend"], how="left")
res = res.rename(columns={"mend": "date"})
res = res.drop_duplicates(["cusip", "date"])
res["value"] = res["value"].astype("float64")
res["date"] = res["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
res[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
