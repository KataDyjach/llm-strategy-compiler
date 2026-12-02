import numpy as np
import pandas as pd

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

# ---------- base (return month) ----------
base = pd.read_parquet("/inputs/base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
base = base.drop_duplicates(["cusip", "date"], keep="first")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[np.isfinite(base["r_exc"])][["cusip", "date", "r_exc"]]

# ---------- lagged characteristics ----------
ch = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CHARS)
ch["date"] = pd.to_datetime(ch["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
ch = ch.drop_duplicates(["cusip", "date"], keep="first")
ch["date"] = ch["date"] + pd.offsets.MonthEnd(1)   # formation month -> return month
ch = ch[ch["date"] <= "2020-09-30"]

# ---------- ICE eligibility fields (formation month) ----------
ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
ice = ice.drop_duplicates(["cusip", "date"], keep="first")
ice["date"] = ice["date"] + pd.offsets.MonthEnd(1)
ice = ice[ice["date"] <= "2020-09-30"]

# ---------- FISD ----------
fisd = pd.read_parquet("/inputs/fisd_universe.parquet")
fisd = fisd.drop_duplicates("cusip", keep="first")
off = pd.to_datetime(fisd["offering_date"], errors="coerce")
mat = pd.to_datetime(fisd["maturity"], errors="coerce")
fisd["years"] = (mat - off).dt.days / 365.25
fisd["years"] = (mat - off) / np.timedelta64(1, "D") / 365.25
fisd_ok = (fisd["coupon_type"].isin(["F", "Z"]) & (fisd["years"] >= 1.5)
           & ~((fisd["private_placement"] == "Y") & (fisd["rule_144a"] != "Y")))
fisd["fisd_ok"] = fisd_ok.fillna(False).astype(bool)
fisd = fisd[["cusip", "fisd_ok"]]

# ---------- merge ----------
df = base.merge(ch, on=["cusip", "date"], how="inner")
del base, ch
df = df.merge(ice, on=["cusip", "date"], how="inner")
df = df.merge(fisd, on="cusip", how="inner")
df = df[df["fisd_ok"]]

# observation requirements
df[CHARS] = df[CHARS].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=CHARS + ["composite_rating", "amount_outstanding", "r_exc"])
df = df[~df["in_default"].astype(bool)]

# size thresholds (thousands USD)
d = df["date"]
ig = df["composite_rating"] <= 10
thr_ig = np.where(d <= pd.Timestamp("2004-11-30"), 150000.0, 250000.0)
thr_hy = np.where(d <= pd.Timestamp("2016-09-30"), 100000.0, 250000.0)
thr = np.where(ig, thr_ig, thr_hy)
df = df[df["amount_outstanding"].to_numpy() >= thr]

# OAS and duration screens
eps = 1e-12
df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25)]

# minimum cross-section
cnt = df.groupby("date")["cusip"].transform("size")
df = df[cnt > 29].copy()

# scaling
dts = 4.25 * df["spread_dur"] * df["oas"]
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ranking
df = df.sort_values(["date", "cusip"]).reset_index(drop=True)
g = df.groupby("date")
for c in CHARS:
    r = g[c].rank(method="average")
    mx = r.groupby(df["date"]).transform("max")
    denom = (mx - 1).where(mx > 1)
    df[c] = (r - 1) / denom - 0.5

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]]
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
