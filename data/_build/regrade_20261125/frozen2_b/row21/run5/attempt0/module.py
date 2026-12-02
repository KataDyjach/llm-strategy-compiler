import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"


def ym(s):
    d = pd.to_datetime(s)
    return d.dt.year * 12 + d.dt.month - 1


# ---------------- annual accounts (main + D1 families) ----------------
acols = ["GVKEY", "datadate", "fyear", "at", "ceq", "cogs", "dp", "lt", "pstk",
         "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]
lcols = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]
main = pd.read_parquet(IN + "ccm_annual.parquet", columns=list(dict.fromkeys(acols + lcols[1:])))
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=list(dict.fromkeys(acols + lcols[1:])))

links = pd.concat([main[lcols], d1[lcols]], ignore_index=True).drop_duplicates()

d1_g = set(d1["GVKEY"].unique())
main_use = main[~main["GVKEY"].isin(d1_g)]
ann = pd.concat([main_use[acols], d1[acols]], ignore_index=True)
ann["_ord"] = np.arange(len(ann))
ann["datadate"] = pd.to_datetime(ann["datadate"])
ann["pri"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "pri", "datadate", "_ord"], kind="mergesort")
items = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]
g = ann.groupby(["GVKEY", "fyear"], sort=False)
comb = g[items].first()
comb["datadate"] = g["datadate"].max()
comb = comb.reset_index()

# ---------------- bank family ----------------
bm = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
bd = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
bank = pd.concat([bm[~bm["GVKEY"].isin(set(bd["GVKEY"].unique()))], bd], ignore_index=True)
bank = bank.groupby(["GVKEY", "fyear"], sort=False)["tcoe"].first().reset_index()
comb = comb.merge(bank, on=["GVKEY", "fyear"], how="left")

# ---------------- CRSP fallback for industry code ----------------
need = comb["tcoe"].isna() & comb["sich"].isna()
comb["siccd"] = np.nan
if need.any():
    nd = comb.loc[need, ["GVKEY", "fyear", "datadate"]].copy()
    nd["_i"] = nd.index
    lk = links.copy()
    lk["ld"] = pd.to_datetime(lk["LINKDT"], errors="coerce")
    le = lk["LINKENDDT"].astype("string")
    lk["le"] = pd.to_datetime(le.where(le != "E"), errors="coerce")
    m = nd.merge(lk, on="GVKEY", how="inner")
    ok = (m["ld"].isna() | (m["ld"] <= m["datadate"])) & (m["le"].isna() | (m["le"] >= m["datadate"]))
    m = m[ok].copy()
    m["lp"] = m["LINKPRIM"].map({"P": 0, "C": 1}).fillna(2)
    m = m.sort_values(["_i", "lp", "LPERMNO"]).drop_duplicates("_i")
    m["ym"] = m["datadate"].dt.year * 12 + m["datadate"].dt.month - 1
    cr = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
    cr = cr[cr["SICCD"] > 0]
    cr["ym"] = ym(cr["MthCalDt"])
    cr = cr.drop_duplicates(["PERMNO", "ym"], keep="first")[["PERMNO", "ym", "SICCD"]]
    m = m.merge(cr, left_on=["LPERMNO", "ym"], right_on=["PERMNO", "ym"], how="left")
    comb.loc[m["_i"].values, "siccd"] = m["SICCD"].values

# ---------------- branch & profitability ----------------
sic = comb["sich"].where(comb["sich"].notna(), comb["siccd"])
is_bank = comb["tcoe"].notna()
fin = (sic >= 6000) & (sic <= 6799)
branch = np.where(is_bank, 1, np.where(sic.isna(), -1, np.where(fin, 2, 0)))
comb["branch"] = branch

pref = comb["pstkrv"].where(comb["pstkrv"].notna(), comb["pstkl"])
pref = pref.where(pref.notna(), comb["pstk"]).fillna(0.0)
be = (comb["seq"] - pref)
be = be.where(comb["seq"].notna(), comb["ceq"])
be = be.where(be.notna(), comb["at"] - comb["lt"] - pref)

nonfin = (comb["revt"] - comb["cogs"]) / comb["at"].where(comb["at"] != 0)
bankp = (comb["revt"] - comb["tcoe"] + comb["dp"]) / be.where(be > 0)
othp = (comb["revt"] - comb["xt"] + comb["dp"]) / be.where(be > 0)
prof = pd.Series(np.nan, index=comb.index)
prof = prof.where(branch != 0, nonfin)
prof = prof.where(branch != 1, bankp)
prof = prof.where(branch != 2, othp)
comb["prof"] = prof.replace([np.inf, -np.inf], np.nan)

cur = comb[["GVKEY", "fyear", "datadate", "branch", "prof"]].copy()
prev = comb[["GVKEY", "fyear", "branch", "prof"]].copy()
prev["fyear"] = prev["fyear"] + 5
prev = prev.rename(columns={"branch": "branch_p", "prof": "prof_p"})
cur = cur.merge(prev, on=["GVKEY", "fyear"], how="left")
valid = (cur["branch"] >= 0) & (cur["branch"] == cur["branch_p"])
cur["chg"] = (cur["prof"] - cur["prof_p"]).where(valid)
cur["avail"] = cur["datadate"].dt.year * 12 + cur["datadate"].dt.month - 1 + 6
cur = cur.sort_values(["GVKEY", "avail", "fyear"]).drop_duplicates(["GVKEY", "avail"], keep="last")
cur = cur[["GVKEY", "avail", "chg"]].sort_values("avail")

# ---------------- bond-month panel ----------------
lp = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lp["cusip"] = lp["cusip"].astype(str).str.strip().str.upper()
lp["date"] = pd.to_datetime(lp["date"]).dt.to_period("M").dt.to_timestamp("M").astype("datetime64[ns]")
lp["m"] = lp["date"].dt.year * 12 + lp["date"].dt.month - 1
lp = lp.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = lp["gvkey"].notna()
q = lp.loc[has, ["gvkey", "m"]].copy()
q["gvkey"] = q["gvkey"].astype("int64")
q["_i"] = q.index
q = q.sort_values("m")
res = pd.merge_asof(q, cur.rename(columns={"GVKEY": "gvkey"}), left_on="m", right_on="avail",
                    by="gvkey", direction="backward")
res.loc[(res["m"] - res["avail"]) >= 12, "chg"] = np.nan
val = pd.Series(np.nan, index=lp.index)
val.loc[res["_i"].values] = res["chg"].values

out = pd.DataFrame({"cusip": lp["cusip"].astype(str), "date": lp["date"],
                    "value": val.astype("float64").values})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet(OUT, index=False)
