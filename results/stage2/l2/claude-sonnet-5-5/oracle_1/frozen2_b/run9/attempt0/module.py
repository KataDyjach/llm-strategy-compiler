import numpy as np
import pandas as pd

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

# ---------- base ----------
base = pd.read_parquet("/inputs/base.parquet",
                       columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[np.isfinite(base["r_exc"])]
base = base[["cusip", "date", "r_exc"]].drop_duplicates(["cusip", "date"])
base["fdate"] = (base["date"] - pd.offsets.MonthEnd(1)).astype("datetime64[ns]")

# ---------- chars (lagged) ----------
ch = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CHARS)
ch["date"] = pd.to_datetime(ch["date"]).astype("datetime64[ns]")
ch = ch.drop_duplicates(["cusip", "date"]).rename(columns={"date": "fdate"})
df = base.merge(ch, on=["cusip", "fdate"], how="inner")
del ch, base

# ---------- ICE ----------
ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating",
                               "amount_outstanding", "in_default"])
ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]")
ice = ice.drop_duplicates(["cusip", "date"]).rename(columns={"date": "fdate"})
df = df.merge(ice, on=["cusip", "fdate"], how="inner")
del ice

# ---------- FISD ----------
fisd = pd.read_parquet("/inputs/fisd_universe.parquet")
fisd = fisd.drop_duplicates("cusip")
df = df.merge(fisd, on="cusip", how="left")
del fisd

# ---------- screens ----------
m = df[CHARS].notna().all(axis=1)
m &= np.isfinite(df[CHARS].to_numpy(dtype="float64")).all(axis=1)
m &= df["composite_rating"].notna() & df["amount_outstanding"].notna()
m &= ~(df["in_default"].fillna(False).astype(bool))
m &= (df["oas"] >= 0.005 - 1e-12) & (df["oas"] <= 0.20 + 1e-12)
m &= df["spread_dur"] >= 0.25

grade = df["composite_rating"]
amt = df["amount_outstanding"]
ig = grade <= 10
ret_date = df["date"]
thr = np.where(ig,
               np.where(ret_date <= pd.Timestamp("2004-11-30"), 150000.0, 250000.0),
               np.where(ret_date <= pd.Timestamp("2016-09-30"), 100000.0, 250000.0))
m &= amt >= thr

off = pd.to_datetime(df["offering_date"], errors="coerce")
mat = pd.to_datetime(df["maturity"], errors="coerce")
yrs = (mat - off).dt.days / 365.25
m &= df["coupon_type"].isin(["F", "Z"])
m &= yrs.notna() & (yrs >= 1.5)
priv = df["private_placement"].fillna("N") == "Y"
exempt = df["rule_144a"].fillna("N") == "Y"
m &= ~(priv & ~exempt)

df = df[m].copy()

# months with more than 29 eligible bonds
cnt = df.groupby("date")["cusip"].transform("size")
df = df[cnt > 29].copy()

# ---------- scaling ----------
dts = 4.25 * df["spread_dur"] * df["oas"]
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---------- ranking ----------
g = df.groupby("date")
for c in CHARS:
    r = g[c].rank(method="average")
    mx = r.groupby(df["date"]).transform("max")
    df[c] = (r - 1.0) / (mx - 1.0) - 0.5

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]]
out = out.sort_values(["date", "cusip"]).reset_index(drop=True)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
