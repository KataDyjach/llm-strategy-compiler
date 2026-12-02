import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

# ---------------- annual accounts ----------------
acols = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT", "datadate", "fyear",
         "at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]
am = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
ad = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols)

# link records (main and D1)
links = pd.concat([am[["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]],
                   ad[["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]]],
                  ignore_index=True).drop_duplicates()

d1_g = set(ad["GVKEY"].unique())
ann = pd.concat([am[~am["GVKEY"].isin(d1_g)], ad], ignore_index=True)
ann["seq_no"] = np.arange(len(ann))
ann["datadate"] = pd.to_datetime(ann["datadate"])
ann["prio"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "prio", "datadate", "seq_no"], kind="mergesort")
items = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]
g = ann.groupby(["GVKEY", "fyear"], sort=False)
rec = g[items].first()
rec["datadate"] = g["datadate"].max()
rec = rec.reset_index()

# ---------------- bank ----------------
bm = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
bd = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
bank = pd.concat([bm[~bm["GVKEY"].isin(set(bd["GVKEY"].unique()))], bd], ignore_index=True)
bank = bank[bank["tcoe"].notna()]
bank = bank.groupby(["GVKEY", "fyear"], sort=False)["tcoe"].first().reset_index()
rec = rec.merge(bank, on=["GVKEY", "fyear"], how="left")
isbank = rec["tcoe"].notna()

# ---------------- CRSP fallback for SIC ----------------
need = (~isbank) & rec["sich"].isna()
rec["siccd"] = np.nan
if need.any():
    cr = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
    cr = cr[cr["SICCD"] > 0].copy()
    cr["ym"] = pd.to_datetime(cr["MthCalDt"]).dt.to_period("M")
    cr = cr.groupby(["PERMNO", "ym"], sort=False)["SICCD"].first().reset_index()

    nr = rec.loc[need, ["GVKEY", "fyear", "datadate"]].copy()
    nr["rid"] = nr.index
    lk = nr.merge(links, on="GVKEY", how="inner")
    dd = lk["datadate"].dt.strftime("%Y-%m-%d")
    st = lk["LINKDT"].fillna("0000-00-00")
    en = lk["LINKENDDT"].fillna("E")
    openend = (en == "E")
    valid = (st <= dd) & (openend | (en >= dd))
    lk = lk[valid].copy()
    lk["pr"] = np.where(lk["LINKPRIM"] == "P", 0, np.where(lk["LINKPRIM"] == "C", 1, 2))
    lk = lk.sort_values(["rid", "pr", "LPERMNO"], kind="mergesort").drop_duplicates("rid")
    lk["ym"] = lk["datadate"].dt.to_period("M")
    lk = lk.merge(cr, left_on=["LPERMNO", "ym"], right_on=["PERMNO", "ym"], how="left")
    rec.loc[lk["rid"].values, "siccd"] = lk["SICCD"].values

sic = rec["sich"].where(rec["sich"].notna(), rec["siccd"])
fin_sic = (sic >= 6000) & (sic <= 6799)
has_info = isbank | sic.notna()
isfin = isbank | fin_sic

# ---------------- profitability ----------------
pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
be = np.where(rec["seq"].notna(), rec["seq"] - pref,
              np.where(rec["ceq"].notna(), rec["ceq"], rec["at"] - rec["lt"] - pref))
be = pd.Series(be, index=rec.index, dtype=float)

nonfin = (rec["revt"] - rec["cogs"]) / rec["at"].where(rec["at"] != 0)
exp_ = np.where(isbank, rec["tcoe"], rec["xt"])
fin = (rec["revt"] - exp_ + rec["dp"]) / be.where(be > 0)
val = np.where(isfin, fin, nonfin)
val = pd.Series(val, index=rec.index, dtype=float)
val[~has_info] = np.nan
val = val.replace([np.inf, -np.inf], np.nan)
rec["val"] = val

# ---------------- availability expansion ----------------
rec["start"] = rec["datadate"].dt.to_period("M") + 6
r = rec[["GVKEY", "fyear", "start", "val"]]
parts = []
for k in range(12):
    t = r.copy()
    t["m"] = t["start"] + k
    parts.append(t)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "m", "start", "fyear"], ascending=[True, True, False, False], kind="mergesort")
ex = ex.drop_duplicates(["GVKEY", "m"])[["GVKEY", "m", "val"]]

# ---------------- panel ----------------
lp = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lp["cusip"] = lp["cusip"].astype(str).str.strip().str.upper()
lp["date"] = pd.to_datetime(lp["date"])
lp["m"] = lp["date"].dt.to_period("M")
lp["GVKEY"] = lp["gvkey"].astype("float64")
ex["GVKEY"] = ex["GVKEY"].astype("float64")
out = lp.merge(ex, on=["GVKEY", "m"], how="left")
out["date"] = (out["m"].dt.to_timestamp(how="end").dt.normalize()).astype("datetime64[ns]")
out["date"] = (out["m"].dt.to_timestamp() + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
out = out.drop_duplicates(["cusip", "date"])
res = pd.DataFrame({"cusip": out["cusip"].astype(str).values,
                    "date": out["date"].values,
                    "value": out["val"].astype("float64").values})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet(OUT, index=False)
