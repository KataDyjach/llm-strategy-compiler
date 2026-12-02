import numpy as np
import pandas as pd
import os

IN = "/inputs/"
OUT = "/output/"

def ym_from_str(s):
    d = pd.to_datetime(s, errors="coerce")
    return d.dt.year * 12 + d.dt.month - 1, d

# ---------------- annual accounts ----------------
acols = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT", "datadate", "fyear",
         "at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]
main = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols)

# link records (main and D1)
links = pd.concat([main[["GVKEY", "LPERMNO", "LINKPRIM", "LINKDT", "LINKENDDT"]],
                   d1[["GVKEY", "LPERMNO", "LINKPRIM", "LINKDT", "LINKENDDT"]]]).drop_duplicates()

d1_g = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_g)]
ann = pd.concat([main, d1], ignore_index=True)
ann["_ord"] = np.arange(len(ann))
items = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]
ann["_prio"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "_prio", "datadate", "_ord"], kind="mergesort")
g = ann.groupby(["GVKEY", "fyear"], sort=False)
rec = g[items].first()
rec["datadate"] = g["datadate"].max()
rec = rec.reset_index()
rec["ddt"] = pd.to_datetime(rec["datadate"], errors="coerce")
rec = rec[rec["ddt"].notna()].copy()
rec["ym"] = rec["ddt"].dt.year * 12 + rec["ddt"].dt.month - 1

# ---------------- bank ----------------
b_main = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
b_d1 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
b_main = b_main[~b_main["GVKEY"].isin(set(b_d1["GVKEY"].unique()))]
bank = pd.concat([b_main, b_d1], ignore_index=True)
bank = bank[bank["tcoe"].notna()]
bank = bank.groupby(["GVKEY", "fyear"], sort=False)["tcoe"].first().reset_index()
rec = rec.merge(bank, on=["GVKEY", "fyear"], how="left")

# ---------------- CRSP fallback for SIC ----------------
need = rec[rec["tcoe"].isna() & rec["sich"].isna()][["GVKEY", "fyear", "datadate"]].copy()
rec["siccd"] = np.nan
if len(need):
    lk = links.copy()
    lk["_ld"] = pd.to_datetime(lk["LINKDT"], errors="coerce")
    le = lk["LINKENDDT"].astype("string")
    lk["_le"] = pd.to_datetime(le.where(le != "E"), errors="coerce")
    lk["_rank"] = np.where(lk["LINKPRIM"] == "P", 0, np.where(lk["LINKPRIM"] == "C", 1, 2))
    need["ddt"] = pd.to_datetime(need["datadate"])
    m = need.merge(lk, on="GVKEY", how="inner")
    ok = (m["_ld"].isna() | (m["_ld"] <= m["ddt"])) & (m["_le"].isna() | (m["_le"] >= m["ddt"]))
    m = m[ok].sort_values(["GVKEY", "fyear", "_rank", "LPERMNO"], kind="mergesort")
    m = m.drop_duplicates(["GVKEY", "fyear"])
    m["ym"] = m["ddt"].dt.year * 12 + m["ddt"].dt.month - 1
    crsp = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
    crsp = crsp[crsp["SICCD"] > 0].copy()
    cd = pd.to_datetime(crsp["MthCalDt"], errors="coerce")
    crsp["ym"] = cd.dt.year * 12 + cd.dt.month - 1
    crsp = crsp.drop_duplicates(["PERMNO", "ym"], keep="first")
    m = m.merge(crsp[["PERMNO", "ym", "SICCD"]], left_on=["LPERMNO", "ym"],
                right_on=["PERMNO", "ym"], how="left")
    m = m[["GVKEY", "fyear", "SICCD"]].rename(columns={"SICCD": "siccd_new"})
    rec = rec.merge(m, on=["GVKEY", "fyear"], how="left")
    rec["siccd"] = rec["siccd_new"].astype(float)
    rec = rec.drop(columns=["siccd_new"])

# ---------------- profitability ----------------
pref = rec["pstkrv"].copy()
pref = pref.fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
be = (rec["seq"] - pref)
be = be.where(rec["seq"].notna(), rec["ceq"])
be = be.where(be.notna(), rec["at"] - rec["lt"] - pref)

sic = rec["sich"].where(rec["sich"].notna(), rec["siccd"])
is_bank = rec["tcoe"].notna()
is_fin_other = (~is_bank) & sic.notna() & (sic >= 6000) & (sic <= 6799)
is_nonfin = (~is_bank) & sic.notna() & ~is_fin_other

val = pd.Series(np.nan, index=rec.index)
# nonfinancial
nf = is_nonfin & rec["at"].notna() & (rec["at"] != 0) & rec["revt"].notna() & rec["cogs"].notna()
val[nf] = (rec["revt"] - rec["cogs"])[nf] / rec["at"][nf]
# bank
bk = is_bank & be.notna() & (be > 0) & rec["revt"].notna() & rec["dp"].notna()
val[bk] = (rec["revt"] - rec["tcoe"] + rec["dp"])[bk] / be[bk]
# other financial
fo = is_fin_other & be.notna() & (be > 0) & rec["revt"].notna() & rec["xt"].notna() & rec["dp"].notna()
val[fo] = (rec["revt"] - rec["xt"] + rec["dp"])[fo] / be[fo]
val = val.replace([np.inf, -np.inf], np.nan)
rec["prof"] = val

# ---------------- availability expansion ----------------
r = rec[["GVKEY", "fyear", "ym", "prof"]].copy()
r["avail"] = r["ym"] + 6
parts = []
for k in range(12):
    t = r[["GVKEY", "fyear", "avail", "prof"]].copy()
    t["m"] = t["avail"] + k
    parts.append(t)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "m", "avail", "fyear"], kind="mergesort")
ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")[["GVKEY", "m", "prof"]]

# ---------------- link panel ----------------
lp = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lp["cusip"] = lp["cusip"].astype(str).str.strip().str.upper()
lp["date"] = pd.to_datetime(lp["date"]).astype("datetime64[ns]")
lp["m"] = lp["date"].dt.year * 12 + lp["date"].dt.month - 1
lp["GVKEY"] = lp["gvkey"].astype("Int64")
lp = lp.drop_duplicates(["cusip", "date"])
lpg = lp.dropna(subset=["GVKEY"]).copy()
lpg["GVKEY"] = lpg["GVKEY"].astype("int64")
lpg = lpg.merge(ex, on=["GVKEY", "m"], how="left")
res = lp[["cusip", "date"]].merge(lpg[["cusip", "date", "prof"]], on=["cusip", "date"], how="left")
res["date"] = (res["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
res = res.rename(columns={"prof": "value"})
res["value"] = res["value"].astype("float64")
res = res.drop_duplicates(["cusip", "date"])

os.makedirs(OUT, exist_ok=True)
res[["cusip", "date", "value"]].to_parquet(OUT + "result.parquet", index=False)
