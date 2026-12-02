import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

# ---------------- annual accounts ----------------
acols_items = ["at", "ceq", "cogs", "dp", "lt", "pstk", "pstkl", "pstkrv",
               "revt", "seq", "xt", "sich"]
base_cols = ["GVKEY", "fyear", "datadate"] + acols_items
link_cols = ["LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]

a_main = pd.read_parquet(IN + "ccm_annual.parquet", columns=base_cols + link_cols)
a_d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=base_cols + link_cols)

d1_gv = set(a_d1["GVKEY"].unique())
a_main_use = a_main[~a_main["GVKEY"].isin(d1_gv)]
ann = pd.concat([a_main_use[base_cols], a_d1[base_cols]], ignore_index=True)
ann["datadate"] = pd.to_datetime(ann["datadate"], errors="coerce")
ann["_ord"] = np.arange(len(ann))
ann["_prio"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "_prio", "datadate", "_ord"], kind="mergesort")
g = ann.groupby(["GVKEY", "fyear"], sort=False)
comb = g[acols_items].first()
comb["datadate"] = g["datadate"].max()
comb = comb.reset_index()
comb = comb[comb["datadate"].notna()].reset_index(drop=True)

# ---------------- bank ----------------
b_main = pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "fyear", "tcoe"])
b_d1 = pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "fyear", "tcoe"])
b_d1_gv = set(b_d1["GVKEY"].unique())
bank = pd.concat([b_main[~b_main["GVKEY"].isin(b_d1_gv)], b_d1], ignore_index=True)
bank = bank[bank["tcoe"].notna()]
bank = bank.drop_duplicates(["GVKEY", "fyear"], keep="first")[["GVKEY", "fyear", "tcoe"]]
comb = comb.merge(bank, on=["GVKEY", "fyear"], how="left")
comb["is_bank"] = comb["tcoe"].notna()

# ---------------- CRSP fallback for industry ----------------
need = comb["sich"].isna() & ~comb["is_bank"]
comb["siccd"] = np.nan
if need.any():
    lk = pd.concat([a_main[["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]],
                    a_d1[["GVKEY", "LINKPRIM", "LPERMNO", "LINKDT", "LINKENDDT"]]],
                   ignore_index=True).drop_duplicates()
    lk["ls"] = pd.to_datetime(lk["LINKDT"], errors="coerce")
    lk["le"] = pd.to_datetime(lk["LINKENDDT"], errors="coerce")  # 'E' -> NaT
    lk["rank"] = np.where(lk["LINKPRIM"] == "P", 0, np.where(lk["LINKPRIM"] == "C", 1, 2))
    q = comb.loc[need, ["GVKEY", "fyear", "datadate"]].copy()
    q["qi"] = q.index
    m = q.merge(lk, on="GVKEY", how="inner")
    ok = (m["ls"].isna() | (m["ls"] <= m["datadate"])) & \
         (m["le"].isna() | (m["datadate"] <= m["le"]))
    m = m[ok].sort_values(["qi", "rank", "LPERMNO"])
    m = m.drop_duplicates("qi", keep="first")
    crsp = pd.read_parquet(IN + "crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "SICCD"])
    crsp = crsp[crsp["SICCD"] > 0]
    dt = pd.to_datetime(crsp["MthCalDt"], errors="coerce")
    crsp["mi"] = dt.dt.year * 12 + dt.dt.month - 1
    crsp = crsp[crsp["mi"].notna()]
    crsp = crsp.drop_duplicates(["PERMNO", "mi"], keep="first")[["PERMNO", "mi", "SICCD"]]
    m["mi"] = m["datadate"].dt.year * 12 + m["datadate"].dt.month - 1
    m = m.merge(crsp, left_on=["LPERMNO", "mi"], right_on=["PERMNO", "mi"], how="left")
    comb.loc[m["qi"].values, "siccd"] = m["SICCD"].values

sic = comb["sich"].where(comb["sich"].notna(), comb["siccd"])
comb["sic_use"] = sic
is_fin_other = (sic >= 6000) & (sic <= 6799)

# ---------------- profitability ----------------
pref = comb["pstkrv"].combine_first(comb["pstkl"]).combine_first(comb["pstk"]).fillna(0.0)
be = np.where(comb["seq"].notna(), comb["seq"] - pref,
              np.where(comb["ceq"].notna(), comb["ceq"],
                       comb["at"] - comb["lt"] - pref))
be = pd.Series(be, index=comb.index).astype(float)

nonfin = (comb["revt"] - comb["cogs"]) / comb["at"].where(comb["at"] != 0)
fin_bank = (comb["revt"] - comb["tcoe"] + comb["dp"]) / be.where(be > 0)
fin_other = (comb["revt"] - comb["xt"] + comb["dp"]) / be.where(be > 0)

val = pd.Series(np.nan, index=comb.index)
nf_mask = ~comb["is_bank"] & sic.notna() & ~is_fin_other
fo_mask = ~comb["is_bank"] & sic.notna() & is_fin_other
val[comb["is_bank"]] = fin_bank[comb["is_bank"]]
val[nf_mask] = nonfin[nf_mask]
val[fo_mask] = fin_other[fo_mask]
val = val.replace([np.inf, -np.inf], np.nan)
comb["val"] = val

# ---------------- expand to observation months ----------------
comb["avail"] = comb["datadate"].dt.year * 12 + comb["datadate"].dt.month - 1 + 6
parts = []
for k in range(12):
    t = comb[["GVKEY", "fyear", "avail", "val"]].copy()
    t["mi"] = t["avail"] + k
    parts.append(t)
exp = pd.concat(parts, ignore_index=True)
exp = exp.sort_values(["GVKEY", "mi", "avail", "fyear"], kind="mergesort")
exp = exp.drop_duplicates(["GVKEY", "mi"], keep="last")[["GVKEY", "mi", "val"]]

# ---------------- bond panel ----------------
lnk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lnk["cusip"] = lnk["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(lnk["date"])
lnk["mi"] = d.dt.year * 12 + d.dt.month - 1
lnk["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
lnk["GVKEY"] = lnk["gvkey"].astype("Int64")
lnk = lnk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = lnk["GVKEY"].notna()
left = pd.DataFrame({"GVKEY": lnk["GVKEY"].fillna(-1).astype("int64"),
                     "mi": lnk["mi"].astype("int64")})
exp["GVKEY"] = exp["GVKEY"].astype("int64")
exp["mi"] = exp["mi"].astype("int64")
mm = left.merge(exp, on=["GVKEY", "mi"], how="left")
value = mm["val"].to_numpy(dtype="float64")
value = np.where(has.to_numpy(), value, np.nan)

res = pd.DataFrame({"cusip": lnk["cusip"].astype(str),
                    "date": lnk["date"],
                    "value": value.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet(OUT, index=False)
