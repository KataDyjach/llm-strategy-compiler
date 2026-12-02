import pandas as pd
import numpy as np

IN = "/inputs/"

# ---------- annual accounts ----------
acols = ["GVKEY", "LINKPRIM", "datadate", "fyear", "at", "ceq", "cogs", "dp", "pstk", "pstkl",
         "pstkrv", "revt", "sale", "seq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols)
ann = pd.concat([a1, a2], ignore_index=True)
ann["GVKEY"] = ann["GVKEY"].astype("int64")
pr = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["_p"] = ann["LINKPRIM"].map(pr).fillna(9)
ann = ann.sort_values(["GVKEY", "datadate", "_p"], kind="mergesort")
# coalesce duplicate rows: first non-missing value per item (primary link first)
val_cols = ["fyear", "at", "ceq", "cogs", "dp", "pstk", "pstkl", "pstkrv", "revt", "sale",
            "seq", "xt", "sich", "sic"]
ann = ann.groupby(["GVKEY", "datadate"], as_index=False, sort=False)[val_cols].first()

b1 = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
b2 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp", "tcoe", "tcor"])
bank = pd.concat([b1, b2], ignore_index=True)
bank["GVKEY"] = bank["GVKEY"].astype("int64")
bank = bank.groupby(["GVKEY", "datadate"], as_index=False)[["dp", "tcoe", "tcor"]].first()
bank = bank.rename(columns={"dp": "dp_b"})
ann = ann.merge(bank, on=["GVKEY", "datadate"], how="left")

# financial classification
sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
fin = (sic >= 6000) & (sic <= 6999)

sales = ann["sale"].fillna(ann["revt"])
# nonfinancial
at = ann["at"].where(ann["at"] != 0)
prof_nf = (sales - ann["cogs"]) / at
# financial
fsales = ann["sale"].fillna(ann["revt"]).fillna(ann["tcor"])
fexp = ann["xt"].fillna(ann["tcoe"])
fdp = ann["dp"].fillna(ann["dp_b"])
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = ann["ceq"].fillna(ann["seq"] - pref)
eq = eq.where(eq != 0)
prof_f = (fsales - fexp + fdp) / eq
ann["prof"] = np.where(fin, prof_f, prof_nf)
ann["prof"] = ann["prof"].replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(ann["datadate"])
ann["dmidx"] = dd.dt.year * 12 + dd.dt.month
ann["start"] = ann["dmidx"] + 6
ann = ann.sort_values(["GVKEY", "fyear", "datadate"]).drop_duplicates(["GVKEY", "fyear"], keep="last")

lag = ann[["GVKEY", "fyear", "prof"]].copy()
lag["fyear"] = lag["fyear"] + 5
lag = lag.rename(columns={"prof": "prof_lag"})
ann = ann.merge(lag, on=["GVKEY", "fyear"], how="left")
ann["chg"] = ann["prof"] - ann["prof_lag"]
rec = ann[["GVKEY", "start", "chg"]].sort_values("start").reset_index(drop=True)

# ---------- bond panel ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["midx"] = d.dt.year * 12 + d.dt.month
link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = link["gvkey"].notna()
left = link.loc[has, ["cusip", "date", "midx", "gvkey"]].copy()
left["GVKEY"] = left["gvkey"].astype("int64")
left = left.sort_values("midx")
m = pd.merge_asof(left, rec.rename(columns={"start": "rstart"}), left_on="midx", right_on="rstart",
                  by="GVKEY", direction="backward")
ok = (m["midx"] - m["rstart"]) <= 11
m["value"] = np.where(ok, m["chg"], np.nan)

out = link[["cusip", "date"]].merge(m[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
