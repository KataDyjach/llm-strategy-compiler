import numpy as np
import pandas as pd
import os

INP = "/inputs/"
ACOLS = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT", "datadate", "fyear",
         "at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq",
         "xt", "sich"]
ITEMS = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]


def midx(s):
    return s.dt.year * 12 + s.dt.month - 1


# ---------------- annual accounts ----------------
am = pd.read_parquet(INP + "ccm_annual.parquet", columns=ACOLS)
ad = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=ACOLS)
am["GVKEY"] = am["GVKEY"].astype("int64")
ad["GVKEY"] = ad["GVKEY"].astype("int64")

# link records (main or D1)
links = pd.concat([am[["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]],
                   ad[["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]]],
                  ignore_index=True).drop_duplicates()
links["ldt"] = pd.to_datetime(links["LINKDT"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
le = links["LINKENDDT"].where(~links["LINKENDDT"].isin(["E"]), None)
links["ledt"] = pd.to_datetime(le, errors="coerce").fillna(pd.Timestamp("2262-01-01"))
links["prank"] = np.where(links["LINKPRIM"] == "P", 0, np.where(links["LINKPRIM"] == "C", 1, 2))

d1_ann = set(ad["GVKEY"].unique())
am = am[~am["GVKEY"].isin(d1_ann)]
ann = pd.concat([am, ad], ignore_index=True)
ann["order"] = np.arange(len(ann))
ann["datadate"] = pd.to_datetime(ann["datadate"])
ann["rank"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "rank", "datadate", "order"], kind="mergesort")
g = ann.groupby(["GVKEY", "fyear"], sort=False)
rec = g[ITEMS].first()
rec["datadate"] = g["datadate"].max()
rec = rec.reset_index()

# ---------------- bank ----------------
bm = pd.read_parquet(INP + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
bd = pd.read_parquet(INP + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
bd_g = set(bd["GVKEY"].unique())
bm = bm[~bm["GVKEY"].isin(bd_g)]
bank = pd.concat([bm, bd], ignore_index=True)
bank = bank[bank["tcoe"].notna()].drop_duplicates(["GVKEY", "fyear"], keep="first")
rec = rec.merge(bank[["GVKEY", "fyear", "tcoe"]], on=["GVKEY", "fyear"], how="left")
rec["is_bank"] = rec["tcoe"].notna()

# ---------------- CRSP fallback SIC ----------------
need = rec[(~rec["is_bank"]) & rec["sich"].isna()][["GVKEY", "fyear", "datadate"]].copy()
rec["crsp_sic"] = np.nan
if len(need):
    m = need.merge(links[["GVKEY", "LPERMNO", "ldt", "ledt", "prank"]], on="GVKEY", how="inner")
    m = m[(m["ldt"] <= m["datadate"]) & (m["datadate"] <= m["ledt"])]
    m = m.sort_values(["GVKEY", "fyear", "prank", "LPERMNO"], kind="mergesort")
    m = m.drop_duplicates(["GVKEY", "fyear"], keep="first")
    cr = pd.read_parquet(INP + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
    cr["mi"] = midx(pd.to_datetime(cr["MthCalDt"]))
    cr = cr[cr["SICCD"].notna() & (cr["SICCD"] > 0)]
    cr = cr.drop_duplicates(["PERMNO", "mi"], keep="first")
    m["mi"] = midx(m["datadate"])
    m = m.merge(cr[["PERMNO", "mi", "SICCD"]], left_on=["LPERMNO", "mi"],
                right_on=["PERMNO", "mi"], how="left")
    m = m[["GVKEY", "fyear", "SICCD"]].rename(columns={"SICCD": "crsp_sic"})
    rec = rec.drop(columns="crsp_sic").merge(m, on=["GVKEY", "fyear"], how="left")

# ---------------- profitability ----------------
pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
be = (rec["seq"] - pref).where(rec["seq"].notna(),
                               rec["ceq"].where(rec["ceq"].notna(), rec["at"] - rec["lt"] - pref))
sic = rec["sich"].where(rec["sich"].notna(), rec["crsp_sic"])
fin_other = (sic >= 6000) & (sic <= 6799)
has_ind = rec["is_bank"] | sic.notna()
is_fin = rec["is_bank"] | fin_other

num_fin = np.where(rec["is_bank"], rec["revt"] - rec["tcoe"] + rec["dp"], rec["revt"] - rec["xt"] + rec["dp"])
num_fin = pd.Series(num_fin, index=rec.index)
val_fin = (num_fin / be).where(be > 0)
val_non = ((rec["revt"] - rec["cogs"]) / rec["at"]).where(rec["at"].notna() & (rec["at"] != 0))
val = pd.Series(np.where(is_fin, val_fin, val_non), index=rec.index)
val = val.where(has_ind)
val = val.replace([np.inf, -np.inf], np.nan)
rec["val"] = val.astype("float64")

# ---------------- expand to observation months ----------------
rec["avail"] = midx(rec["datadate"]) + 6
r = rec[["GVKEY", "fyear", "avail", "val"]]
parts = []
for k in range(12):
    t = r.copy()
    t["mi"] = t["avail"] + k
    parts.append(t)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "mi", "avail", "fyear"], kind="mergesort")
ex = ex.drop_duplicates(["GVKEY", "mi"], keep="last")[["GVKEY", "mi", "val"]]

# ---------------- panel ----------------
lk = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"]).astype("datetime64[ns]")
lk["mi"] = midx(lk["date"])
lk["GVKEY"] = lk["gvkey"].astype("Int64")
lk["gk"] = lk["GVKEY"].astype("float64")
ex["gk"] = ex["GVKEY"].astype("float64")
out = lk.merge(ex[["gk", "mi", "val"]], on=["gk", "mi"], how="left")
out["date"] = (out["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
res = pd.DataFrame({"cusip": out["cusip"].astype(str),
                    "date": out["date"],
                    "value": out["val"].astype("float64")})
res = res.drop_duplicates(["cusip", "date"], keep="first")
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
