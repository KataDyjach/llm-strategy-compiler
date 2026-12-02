import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "dp", "ebitda", "ib", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "xt", "sich"]


def ym(s):
    d = pd.to_datetime(s, errors="coerce")
    return d.dt.year * 12 + d.dt.month - 1


# ---------------- panel ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["ym"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
link["out_date"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "ym"]).reset_index(drop=True)
link["gvkey"] = link["gvkey"].astype("Int64")

# ---------------- annual family ----------------
acols = ["GVKEY", "datadate", "fyear"] + ITEMS
am = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols + ["LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"])
ad = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols + ["LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"])
am["ord"] = np.arange(len(am))
ad["ord"] = np.arange(len(ad))
d1keys = set(ad["GVKEY"].unique())
ann = pd.concat([am[~am["GVKEY"].isin(d1keys)], ad], ignore_index=True)
ann["dd"] = pd.to_datetime(ann["datadate"], errors="coerce")
ann["prio"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann["src"] = np.r_[np.zeros((~am["GVKEY"].isin(d1keys)).sum()), np.ones(len(ad))]
ann = ann.sort_values(["GVKEY", "fyear", "prio", "dd", "src", "ord"], kind="mergesort")
g = ann.groupby(["GVKEY", "fyear"], sort=False)
comb = g[ITEMS].first()
comb["dd"] = g["dd"].max()
comb = comb.reset_index()
comb["avail"] = comb["dd"].dt.year * 12 + comb["dd"].dt.month - 1 + 6
comb = comb[comb["dd"].notna()]

# bank family
bm = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
bd = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
bd1keys = set(bd["GVKEY"].unique())
bank = pd.concat([bm[~bm["GVKEY"].isin(bd1keys)], bd], ignore_index=True)
bank = bank[bank["tcoe"].notna()].drop_duplicates(["GVKEY", "fyear"], keep="first")
bank = bank.rename(columns={"tcoe": "tcoe_b"})
comb = comb.merge(bank, on=["GVKEY", "fyear"], how="left")

# restrict to panel gvkeys
pg = set(link["gvkey"].dropna().astype(np.int64).unique())
comb = comb[comb["GVKEY"].isin(pg)].reset_index(drop=True)

# ---------------- industry fallback via CRSP ----------------
need = comb["sich"].isna() & comb["tcoe_b"].isna()
fb = comb.loc[need, ["GVKEY", "fyear", "dd"]].copy()
lk = pd.concat([am[["GVKEY", "LPERMNO", "LINKPRIM", "LINKDT", "LINKENDDT"]],
                ad[["GVKEY", "LPERMNO", "LINKPRIM", "LINKDT", "LINKENDDT"]]], ignore_index=True)
lk = lk[lk["GVKEY"].isin(set(fb["GVKEY"]))].drop_duplicates()
lk["s"] = pd.to_datetime(lk["LINKDT"], errors="coerce")
lk["e"] = pd.to_datetime(lk["LINKENDDT"].where(lk["LINKENDDT"] != "E"), errors="coerce")
lk["s"] = lk["s"].fillna(pd.Timestamp("1900-01-01"))
lk["e"] = lk["e"].fillna(pd.Timestamp("2262-01-01"))
lk["pr"] = np.where(lk["LINKPRIM"] == "P", 0, np.where(lk["LINKPRIM"] == "C", 1, 2))
m = fb.reset_index().merge(lk, on="GVKEY")
m = m[(m["s"] <= m["dd"]) & (m["dd"] <= m["e"])]
m = m.sort_values(["index", "pr", "LPERMNO"]).drop_duplicates("index")
cr = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
cr = cr[cr["SICCD"] > 0]
cr["ym"] = ym(cr["MthCalDt"])
cr = cr.drop_duplicates(["PERMNO", "ym"], keep="first")
m["ym"] = m["dd"].dt.year * 12 + m["dd"].dt.month - 1
m = m.merge(cr[["PERMNO", "ym", "SICCD"]], left_on=["LPERMNO", "ym"], right_on=["PERMNO", "ym"], how="left")
comb["siccd"] = np.nan
comb.loc[m["index"].values, "siccd"] = m["SICCD"].values

# ---------------- profitability per record ----------------
sic = comb["sich"].fillna(comb["siccd"])
is_bank = comb["tcoe_b"].notna()
has_ind = sic.notna()
fin = is_bank | (sic >= 6000) & (sic <= 6799)

pref = comb["pstkrv"].fillna(comb["pstkl"]).fillna(comb["pstk"]).fillna(0.0)
be = (comb["seq"] - pref)
be = be.where(comb["seq"].notna(), comb["ceq"])
be = be.where(comb["seq"].notna() | comb["ceq"].notna(), comb["at"] - comb["lt"] - pref)

exp_ = np.where(is_bank, comb["tcoe_b"], comb["xt"])
fin_val = (comb["revt"] - exp_ + comb["dp"]) / be
fin_val = fin_val.where((be > 0) & comb["revt"].notna() & pd.Series(exp_, index=comb.index).notna() & comb["dp"].notna())
nf_val = (comb["revt"] - comb["cogs"]) / comb["at"]
nf_val = nf_val.where((comb["at"] != 0) & comb["at"].notna() & comb["revt"].notna() & comb["cogs"].notna())
val = np.where(fin, fin_val, nf_val)
val = pd.Series(val, index=comb.index).where(is_bank | has_ind)
val = val.replace([np.inf, -np.inf], np.nan)
comb["val"] = val

# ---------------- expand to months ----------------
rec = comb[["GVKEY", "fyear", "avail", "val"]]
rep = pd.concat([rec.assign(ym=rec["avail"] + k) for k in range(12)], ignore_index=True)
rep = rep.sort_values(["GVKEY", "ym", "avail", "fyear"])
rep = rep.drop_duplicates(["GVKEY", "ym"], keep="last")[["GVKEY", "ym", "val"]]

pn = link.dropna(subset=["gvkey"]).copy()
pn["GVKEY"] = pn["gvkey"].astype(np.int64)
res = pn.merge(rep, on=["GVKEY", "ym"], how="left")
out = link[["cusip", "out_date", "ym"]].merge(res[["cusip", "ym", "val"]], on=["cusip", "ym"], how="left")
out = out.rename(columns={"out_date": "date", "val": "value"})[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
