import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

# ---------------- link ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["ym"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["gvkey"] = link["gvkey"].astype("Int64")
link = link.drop_duplicates(["cusip", "ym"], keep="first").reset_index(drop=True)
gv_needed = set(link["gvkey"].dropna().astype("int64").unique())

# ---------------- annual ----------------
acols = ["GVKEY", "datadate", "fyear", "at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl",
         "pstkrv", "revt", "seq", "xt", "sich"]
lcols = ["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]
am_full = pd.read_parquet(IN + "ccm_annual.parquet", columns=list(dict.fromkeys(acols + lcols[1:])))
ad_full = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=list(dict.fromkeys(acols + lcols[1:])))

# link records (main or D1)
links = pd.concat([am_full[lcols], ad_full[lcols]], ignore_index=True)
links = links.drop_duplicates()
links["ld"] = pd.to_datetime(links["LINKDT"], errors="coerce")
le = links["LINKENDDT"].where(~links["LINKENDDT"].astype(str).isin(["E", "e"]), None)
links["le"] = pd.to_datetime(le, errors="coerce")
links["prio"] = np.where(links["LINKPRIM"] == "P", 0, np.where(links["LINKPRIM"] == "C", 1, 2))
links = links[links["GVKEY"].isin(gv_needed)]

d1_gv = set(ad_full["GVKEY"].unique())
am = am_full[~am_full["GVKEY"].isin(d1_gv)][acols]
ad = ad_full[acols]
ann = pd.concat([am, ad], ignore_index=True)
ann = ann[ann["GVKEY"].isin(gv_needed)].copy()
ann["order"] = np.arange(len(ann))
ann["dd"] = pd.to_datetime(ann["datadate"])
ann["pr"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "pr", "dd", "order"], kind="mergesort")
items = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv", "revt", "seq", "xt", "sich"]
g = ann.groupby(["GVKEY", "fyear"], sort=False)
rec = g[items].first()
rec["dd"] = g["dd"].max()
rec = rec.reset_index()

# ---------------- bank ----------------
bm = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
bd = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
bd_gv = set(bd["GVKEY"].unique())
bank = pd.concat([bm[~bm["GVKEY"].isin(bd_gv)], bd], ignore_index=True)
bank = bank[bank["tcoe"].notna()]
bank = bank.groupby(["GVKEY", "fyear"], sort=False)["tcoe"].first().reset_index()
rec = rec.merge(bank, on=["GVKEY", "fyear"], how="left")

# ---------------- CRSP fallback ----------------
rec["need_sic"] = rec["tcoe"].isna() & rec["sich"].isna()
need = rec.loc[rec["need_sic"], ["GVKEY", "fyear", "dd"]].copy()
rec["siccd"] = np.nan
if len(need):
    m = need.reset_index().merge(links[["GVKEY", "LPERMNO", "ld", "le", "prio"]], on="GVKEY", how="inner")
    ok = ((m["ld"].isna()) | (m["ld"] <= m["dd"])) & ((m["le"].isna()) | (m["le"] >= m["dd"]))
    m = m[ok].sort_values(["index", "prio", "LPERMNO"], kind="mergesort").drop_duplicates("index")
    crsp = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "SICCD", "MthCalDt"])
    crsp = crsp[crsp["SICCD"].notna() & (crsp["SICCD"] > 0)]
    crsp["ym"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
    crsp = crsp.drop_duplicates(["PERMNO", "ym"], keep="first")
    m["ym"] = m["dd"].dt.to_period("M")
    m = m.merge(crsp[["PERMNO", "ym", "SICCD"]], left_on=["LPERMNO", "ym"],
                right_on=["PERMNO", "ym"], how="left")
    rec.loc[m["index"].values, "siccd"] = m["SICCD"].values

# ---------------- profitability per record ----------------
pref = rec["pstkrv"].fillna(rec["pstkl"]).fillna(rec["pstk"]).fillna(0.0)
be = np.where(rec["seq"].notna(), rec["seq"] - pref,
              np.where(rec["ceq"].notna(), rec["ceq"], rec["at"] - rec["lt"] - pref))
be = pd.Series(be, index=rec.index).astype(float)

is_bank = rec["tcoe"].notna()
ind = rec["sich"].fillna(rec["siccd"])
is_fin_other = (~is_bank) & ind.between(6000, 6799)
is_nonfin = (~is_bank) & ind.notna() & ~ind.between(6000, 6799)

val = pd.Series(np.nan, index=rec.index)
be_pos = be > 0
v_bank = (rec["revt"] - rec["tcoe"] + rec["dp"]) / be
v_fin = (rec["revt"] - rec["xt"] + rec["dp"]) / be
v_non = (rec["revt"] - rec["cogs"]) / rec["at"]
val = val.where(~(is_bank & be_pos), v_bank)
val = val.where(~(is_fin_other & be_pos), v_fin)
val = val.where(~(is_nonfin & rec["at"].notna() & (rec["at"] != 0)), v_non)
val = val.replace([np.inf, -np.inf], np.nan)
rec["val"] = val

# ---------------- availability expansion ----------------
rec["avail"] = rec["dd"].dt.to_period("M") + 6
rec = rec[["GVKEY", "fyear", "avail", "val"]]
parts = []
for k in range(12):
    t = rec.copy()
    t["ym"] = t["avail"] + k
    parts.append(t)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "ym", "avail", "fyear"], kind="mergesort")
ex = ex.drop_duplicates(["GVKEY", "ym"], keep="last")[["GVKEY", "ym", "val"]]

# ---------------- merge to panel ----------------
link["gv"] = link["gvkey"].astype("float64")
ex["GVKEY"] = ex["GVKEY"].astype("float64")
res = link.merge(ex, left_on=["gv", "ym"], right_on=["GVKEY", "ym"], how="left")
res["date"] = res["ym"].dt.to_timestamp(how="end").dt.normalize()
res["date"] = res["date"].astype("datetime64[ns]")
out = pd.DataFrame({"cusip": res["cusip"].astype(str),
                    "date": res["date"],
                    "value": res["val"].astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet(OUT, index=False)
