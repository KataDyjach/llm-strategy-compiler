import numpy as np
import pandas as pd

CH = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
      "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
      "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
      "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

# base: return month panel
base = pd.read_parquet("/inputs/base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[base["r_exc"].notna() & np.isfinite(base["r_exc"])]
base = base[["cusip", "date", "r_exc"]].drop_duplicates(["cusip", "date"])

# characteristics lagged one month: formation date + 1 month end = return month
ch = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CH)
ch["date"] = pd.to_datetime(ch["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(1)
ch = ch.drop_duplicates(["cusip", "date"])
df = base.merge(ch, on=["cusip", "date"], how="inner")
del ch, base

# ICE eligibility fields, formation month -> return month
ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(1)
ice = ice.drop_duplicates(["cusip", "date"])
df = df.merge(ice, on=["cusip", "date"], how="inner")
del ice

fisd = pd.read_parquet("/inputs/fisd_universe.parquet")
fisd = fisd.drop_duplicates("cusip")
df = df.merge(fisd, on="cusip", how="left")
del fisd

# observation requirements
ok = df[CH].notna().all(axis=1) & np.isfinite(df[CH].to_numpy(dtype="float64")).all(axis=1)
ok &= df["composite_rating"].notna() & df["amount_outstanding"].notna()
df = df[ok].copy()

# default flag
df = df[~df["in_default"].fillna(False).astype(bool)]

# OAS and duration screens (unranked)
df = df[(df["oas"] >= 0.005 - 1e-12) & (df["oas"] <= 0.20 + 1e-12) & (df["spread_dur"] >= 0.25)]

# amount outstanding thresholds (thousands USD)
ig = df["composite_rating"] <= 10
d = df["date"]
thr_ig = np.where(d <= pd.Timestamp("2004-11-30"), 150000.0, 250000.0)
thr_hy = np.where(d <= pd.Timestamp("2016-09-30"), 100000.0, 250000.0)
thr = np.where(ig, thr_ig, thr_hy)
df = df[df["amount_outstanding"] >= thr]

# FISD screens
off = pd.to_datetime(df["offering_date"], errors="coerce")
mat = pd.to_datetime(df["maturity"], errors="coerce")
years = (mat - off).dt.days / 365.25
cond = df["coupon_type"].isin(["F", "Z"]) & off.notna() & mat.notna() & (years >= 1.5)
priv = df["private_placement"].fillna("N").eq("Y")
exempt = df["rule_144a"].fillna("N").eq("Y")
cond &= ~(priv & ~exempt)
df = df[cond.values]

# month size
cnt = df.groupby("date")["cusip"].transform("size")
df = df[cnt > 29].copy()

# scaling
dts = 4.25 * df["spread_dur"] * df["oas"]
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ranking
g = df.groupby("date")
for c in CH:
    r = g[c].rank(method="average")
    mx = r.groupby(df["date"]).transform("max")
    df[c] = np.where(mx > 1, (r - 1) / (mx - 1) - 0.5, np.nan)

out = df[["cusip", "date"] + CH + ["r_exc", "scale_den", "r_dts"]].sort_values(["date", "cusip"]).reset_index(drop=True)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
