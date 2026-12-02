import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link["period"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["date_out"] = link["period"].dt.to_timestamp("M").astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "period"], keep="first").reset_index(drop=True)

# ---------- annual accounts ----------
acols = ["GVKEY", "LINKPRIM", "datadate", "fyear", "at", "ceq", "cogs", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "xt", "sich", "sic", "dp"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols)
ann = pd.concat([a1, a2], ignore_index=True)
ann = ann.rename(columns={"GVKEY": "gvkey"})
ann["gvkey"] = ann["gvkey"].astype("int64")
ann["datadate"] = pd.to_datetime(ann["datadate"])
val_cols = ["at", "ceq", "cogs", "lt", "mib", "pstk", "pstkl", "pstkrv", "revt",
            "sale", "seq", "xt", "sich", "sic", "dp", "fyear"]
ann["_nn"] = ann[val_cols].notna().sum(axis=1)
ann["_lp"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = ann.sort_values(["gvkey", "datadate", "_nn", "_lp"], ascending=[True, True, False, True])
ann = ann.groupby(["gvkey", "datadate"], as_index=False)[val_cols].first()

# bank
b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
bank = pd.concat([b1, b2], ignore_index=True).rename(columns={"GVKEY": "gvkey", "dp": "dp_b"})
bank["gvkey"] = bank["gvkey"].astype("int64")
bank["datadate"] = pd.to_datetime(bank["datadate"])
bank = bank.groupby(["gvkey", "datadate"], as_index=False).first()
ann = ann.merge(bank, on=["gvkey", "datadate"], how="left")

# ---------- profitability ----------
sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"])
ann["fin"] = (sic >= 6000) & (sic <= 6999)

sales = ann["sale"].fillna(ann["revt"]).fillna(ann["tcor"])
at = ann["at"].where(ann["at"] > 0)
ann["p_nf"] = (ann["sale"].fillna(ann["revt"]) - ann["cogs"]) / at

pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq_seq = ann["seq"]
eq_alt1 = ann["ceq"] + ann["pstk"].fillna(0.0)
eq_alt2 = ann["at"] - ann["lt"] - ann["mib"].fillna(0.0)
seq_total = eq_seq.fillna(eq_alt1).fillna(eq_alt2)
eq_ex = seq_total - pref
eq_ex = eq_ex.where(eq_ex != 0)
exp = ann["xt"].fillna(ann["tcoe"])
dep = ann["dp"].fillna(ann["dp_b"])
ann["p_f"] = (sales - exp + dep) / eq_ex
ann = ann.replace([np.inf, -np.inf], np.nan)

# one record per gvkey-fyear (latest datadate)
ann = ann.sort_values(["gvkey", "fyear", "datadate"]).drop_duplicates(["gvkey", "fyear"], keep="last")

prev = ann[["gvkey", "fyear", "p_nf", "p_f"]].copy()
prev["fyear"] = prev["fyear"] + 5
prev = prev.rename(columns={"p_nf": "p_nf_l", "p_f": "p_f_l"})
ann = ann.merge(prev, on=["gvkey", "fyear"], how="left")
ann["value"] = np.where(ann["fin"], ann["p_f"] - ann["p_f_l"], ann["p_nf"] - ann["p_nf_l"])
ann["value"] = ann["value"].astype(float)

# ---------- expand to usable months ----------
ann["start"] = ann["datadate"].dt.to_period("M") + 6
rec = ann[["gvkey", "datadate", "start", "value"]].copy()
parts = []
for k in range(12):
    r = rec.copy()
    r["period"] = r["start"] + k
    parts.append(r[["gvkey", "period", "datadate", "value"]])
exp_df = pd.concat(parts, ignore_index=True)
exp_df = exp_df.sort_values(["gvkey", "period", "datadate"]).drop_duplicates(["gvkey", "period"], keep="last")
exp_df = exp_df[["gvkey", "period", "value"]]

# ---------- merge to bonds ----------
link["gvkey"] = link["gvkey"].astype("Int64")
valid = link["gvkey"].notna()
lk = link.loc[valid, ["cusip", "period", "gvkey"]].copy()
lk["gvkey"] = lk["gvkey"].astype("int64")
lk = lk.merge(exp_df, on=["gvkey", "period"], how="left")
lk = lk[["cusip", "period", "value"]]

out = link[["cusip", "period", "date_out"]].merge(lk, on=["cusip", "period"], how="left")
out = out.drop_duplicates(["cusip", "period"])
res = pd.DataFrame({
    "cusip": out["cusip"].astype(str),
    "date": pd.to_datetime(out["date_out"]).astype("datetime64[ns]"),
    "value": out["value"].astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
