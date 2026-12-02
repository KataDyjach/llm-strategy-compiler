import numpy as np
import pandas as pd

CH = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
      "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
      "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
      "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

# ---------- base (return month) ----------
base = pd.read_parquet("/inputs/base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base = base.drop_duplicates(["cusip", "date"])
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[np.isfinite(base["r_exc"])]
base = base[["cusip", "date", "r_exc"]]
base["fdate"] = base["date"] - pd.offsets.MonthEnd(1)   # formation month

# ---------- characteristics (lagged) ----------
chars = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CH)
chars["date"] = pd.to_datetime(chars["date"]).astype("datetime64[ns]")
chars = chars.drop_duplicates(["cusip", "date"]).rename(columns={"date": "fdate"})
chars = chars.replace([np.inf, -np.inf], np.nan)

# ---------- ICE ----------
ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]")
ice = ice.drop_duplicates(["cusip", "date"]).rename(columns={"date": "fdate"})

# ---------- FISD ----------
fisd = pd.read_parquet("/inputs/fisd_universe.parquet")
fisd = fisd.drop_duplicates("cusip")
fisd["maturity"] = pd.to_datetime(fisd["maturity"], errors="coerce").astype("datetime64[ns]")
fisd["offering_date"] = pd.to_datetime(fisd["offering_date"], errors="coerce").astype("datetime64[ns]")

df = base.merge(chars, on=["cusip", "fdate"], how="inner")
df = df.merge(ice, on=["cusip", "fdate"], how="inner")
df = df.merge(fisd, on="cusip", how="inner")

# all 29 characteristics observed
df = df.dropna(subset=CH)

# ---------- universe reconstruction (formation month) ----------
m = df["coupon_type"].isin(["F", "Z"])
m &= df["private_placement"].fillna("N").ne("Y")
m &= df["rule_144a"].fillna("N").ne("Y")
m &= df["in_default"].fillna(True).eq(False)
m &= df["composite_rating"].notna() & (df["composite_rating"] < 22)
m &= df["amount_outstanding"].notna()
ig = df["composite_rating"] <= 10
min_amt = np.where(ig, 250000.0, 100000.0)
m &= df["amount_outstanding"] >= min_amt
# at least one year to maturity at formation
m &= df["maturity"].notna() & (df["maturity"] >= df["fdate"] + pd.DateOffset(years=1))
# original term at least 18 months (when offering date known)
orig_ok = df["offering_date"].isna() | (df["maturity"] >= df["offering_date"] + pd.DateOffset(months=18))
m &= orig_ok
df = df[m]

# ---------- screens on unranked lagged values ----------
eps = 1e-12
df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25 - eps)]

# ---------- scaling ----------
dts = df["spread_dur"] * df["oas"] * 100.0   # duration x spread (spread in percent)
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]
df = df[np.isfinite(df["r_dts"])]

# ---------- cross-sectional ranks ----------
g = df.groupby("date")
n = g["cusip"].transform("size").astype("float64")
for c in CH:
    r = g[c].rank(method="average")
    df[c] = np.where(n > 1, (r - 1.0) / (n - 1.0).where(n > 1, 1.0) - 0.5, 0.0)

out = df[["cusip", "date"] + CH + ["r_exc", "scale_den", "r_dts"]].sort_values(["date", "cusip"]).reset_index(drop=True)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
