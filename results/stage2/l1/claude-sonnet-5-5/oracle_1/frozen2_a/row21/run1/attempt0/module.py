import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

# ---------------- link ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mend"] = link["date"] + pd.offsets.MonthEnd(0)
link["mi"] = link["mend"].dt.year * 12 + link["mend"].dt.month - 1
link = link.drop_duplicates(["cusip", "mi"], keep="first").reset_index(drop=True)

# ---------------- annual accounts ----------------
cols = ["GVKEY", "LINKPRIM", "datadate", "fyear", "at", "ceq", "cogs", "dp", "pstk",
        "pstkl", "pstkrv", "revt", "sale", "seq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
ann = pd.concat([a1, a2], ignore_index=True)
ann = ann.rename(columns={"GVKEY": "gvkey"})
ann["datadate"] = pd.to_datetime(ann["datadate"])

bk = pd.concat([pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp"]),
                pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp"])],
               ignore_index=True)
bk = bk.rename(columns={"GVKEY": "gvkey", "dp": "dp_bk"})
bk["datadate"] = pd.to_datetime(bk["datadate"])
bk = bk.dropna(subset=["dp_bk"]).drop_duplicates(["gvkey", "datadate"])
ann = ann.merge(bk, on=["gvkey", "datadate"], how="left")
ann["dp"] = ann["dp"].fillna(ann["dp_bk"])

# resolve duplicate rows: most complete, then primary link priority
key = ["at", "sale", "revt", "cogs", "xt", "dp", "ceq", "seq"]
ann["ncomp"] = ann[key].notna().sum(axis=1)
ann["prio"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = ann.sort_values(["gvkey", "datadate", "ncomp", "prio"], ascending=[True, True, False, True])
ann = ann.drop_duplicates(["gvkey", "datadate"], keep="first")
ann = ann.sort_values(["gvkey", "fyear", "datadate"]).drop_duplicates(["gvkey", "fyear"], keep="last")

sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
ann["fin"] = (sic >= 6000) & (sic <= 6999)

sales = ann["sale"].fillna(ann["revt"])
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = ann["ceq"].fillna(ann["seq"] - pref)
at = ann["at"]
p_nf = (sales - ann["cogs"]) / at.where(at > 0)
p_f = (sales - ann["xt"] + ann["dp"]) / eq.where(eq > 0)
ann["p_nf"] = p_nf.replace([np.inf, -np.inf], np.nan)
ann["p_f"] = p_f.replace([np.inf, -np.inf], np.nan)
ann["p_cur"] = np.where(ann["fin"], ann["p_f"], ann["p_nf"])

# lag 5 fiscal years (exact)
lag = ann[["gvkey", "fyear", "p_nf", "p_f"]].copy()
lag["fyear"] = lag["fyear"] + 5
lag = lag.rename(columns={"p_nf": "l_nf", "p_f": "l_f"})
ann = ann.merge(lag, on=["gvkey", "fyear"], how="left")
ann["p_lag"] = np.where(ann["fin"], ann["l_f"], ann["l_nf"])
ann["chg"] = ann["p_cur"] - ann["p_lag"]
ann["chg"] = ann["chg"].replace([np.inf, -np.inf], np.nan)

ann["s"] = ann["datadate"].dt.year * 12 + ann["datadate"].dt.month - 1 + 6
rec = ann[["gvkey", "s", "datadate", "chg"]].sort_values(["s", "datadate"]).reset_index(drop=True)
rec["s_key"] = rec["s"]

# ---------------- map to observations ----------------
obs = link.dropna(subset=["gvkey"]).copy()
obs["gvkey"] = obs["gvkey"].astype("int64")
pairs = obs[["gvkey", "mi"]].drop_duplicates().sort_values("mi").reset_index(drop=True)
m = pd.merge_asof(pairs, rec.rename(columns={"s": "s_rec"}), left_on="mi", right_on="s_key",
                  by="gvkey", direction="backward")
m.loc[~(m["mi"] < m["s_rec"] + 12), "chg"] = np.nan
m = m[["gvkey", "mi", "chg"]]

res = link[["cusip", "mend", "mi", "gvkey"]].merge(m, on=["gvkey", "mi"], how="left") if False else None
lk = link.copy()
lk["gvkey"] = lk["gvkey"].astype("Int64")
mm = m.copy()
mm["gvkey"] = mm["gvkey"].astype("Int64")
out = lk.merge(mm, on=["gvkey", "mi"], how="left")
out = out[["cusip", "mend", "chg"]].rename(columns={"mend": "date", "chg": "value"})
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")
out = out.drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet(OUT, index=False)
