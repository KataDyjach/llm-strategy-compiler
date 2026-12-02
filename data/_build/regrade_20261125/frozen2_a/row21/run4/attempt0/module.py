import numpy as np
import pandas as pd
import os

IN = "/inputs/"
OUT = "/output/"

# ---------------- link ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp("M")
link["mon"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype("int64")
link["gvkey"] = link["gvkey"].astype("Int64")

# ---------------- annual accounts ----------------
cols = ["GVKEY", "LINKPRIM", "datadate", "fyear", "at", "ceq", "cogs", "dp", "lt", "mib",
        "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
ann = pd.concat([a1, a2], ignore_index=True)
ann["GVKEY"] = ann["GVKEY"].astype("int64")

# bank dp fallback
b = pd.concat([pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp"]),
               pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp"])],
              ignore_index=True)
b = b.dropna(subset=["dp"]).drop_duplicates(["GVKEY", "datadate"]).rename(columns={"dp": "dp_bank"})
ann = ann.merge(b, on=["GVKEY", "datadate"], how="left")
ann["dp"] = ann["dp"].fillna(ann["dp_bank"])

# resolve duplicate rows: most complete row, then primary link rank
key = ["at", "ceq", "cogs", "dp", "lt", "mib", "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "xt"]
ann["nn"] = ann[key].notna().sum(axis=1)
ann["rank"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = ann.sort_values(["GVKEY", "datadate", "nn", "rank"], ascending=[True, True, False, True])
ann = ann.drop_duplicates(["GVKEY", "datadate"], keep="first")
# one record per fiscal year (latest datadate)
ann = ann.sort_values(["GVKEY", "fyear", "datadate"]).drop_duplicates(["GVKEY", "fyear"], keep="last")

dd = pd.to_datetime(ann["datadate"])
ann["dmon"] = (dd.dt.year * 12 + dd.dt.month - 1).astype("int64")

sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
ann["fin"] = (sic >= 6000) & (sic <= 6999)

pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
sale = ann["sale"].fillna(ann["revt"])
# nonfinancial
nf_den = ann["at"].where(ann["at"] > 0)
ann["p_nf"] = (ann["sale"] - ann["cogs"]) / nf_den
# financial
eq = ann["seq"]
eq = eq.fillna(ann["ceq"] + pref)
eq = eq.fillna(ann["at"] - ann["lt"] - ann["mib"].fillna(0.0))
eq = eq - pref
eq = eq.where(eq > 0)
ann["p_f"] = (sale - ann["xt"] + ann["dp"]) / eq
ann[["p_nf", "p_f"]] = ann[["p_nf", "p_f"]].replace([np.inf, -np.inf], np.nan)

# prior (fyear-5) profitability, same definition type
prior = ann[["GVKEY", "fyear", "p_nf", "p_f"]].copy()
prior["fyear"] = prior["fyear"] + 5
prior = prior.rename(columns={"p_nf": "q_nf", "p_f": "q_f"})
ann = ann.merge(prior, on=["GVKEY", "fyear"], how="left")
cur = np.where(ann["fin"], ann["p_f"], ann["p_nf"])
old = np.where(ann["fin"], ann["q_f"], ann["q_nf"])
ann["chg"] = cur - old

ann["start"] = ann["dmon"] + 6
rec = ann[["GVKEY", "start", "chg"]].sort_values("start").reset_index(drop=True)

# ---------------- match ----------------
lk = link.dropna(subset=["gvkey"]).copy()
lk["gvkey"] = lk["gvkey"].astype("int64")
um = lk[["gvkey", "mon"]].drop_duplicates().sort_values("mon").reset_index(drop=True)
um = um.rename(columns={"gvkey": "GVKEY"})
m = pd.merge_asof(um, rec.rename(columns={"start": "mon_start"}).assign(mon=lambda d: d["mon_start"]),
                  on="mon", by="GVKEY", direction="backward")
m["value"] = np.where((m["mon"] - m["mon_start"]) <= 11, m["chg"], np.nan)
m = m[["GVKEY", "mon", "value"]].rename(columns={"GVKEY": "gvkey"})

res = link[["cusip", "date", "mon", "gvkey"]].copy()
res["gvkey"] = res["gvkey"].astype("float64")
m["gvkey"] = m["gvkey"].astype("float64")
res = res.merge(m, on=["gvkey", "mon"], how="left")
res = res[["cusip", "date", "value"]]
res["value"] = res["value"].astype("float64")
res = res.drop_duplicates(["cusip", "date"], keep="first")

os.makedirs(OUT, exist_ok=True)
res.to_parquet(OUT + "result.parquet", index=False)
