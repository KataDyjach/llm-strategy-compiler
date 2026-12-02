import numpy as np
import pandas as pd
import os

CH = ["age","coupon","fce_val","bp","dte","mom6_eq","ep","mcap","eq_vol","firm_debt",
      "mom6_m","mom6_ind","mom6_rat","bk_lev","mkt_lev","turn_vol","op_lev","prof",
      "prof_chg","rating","d2d","bond_skew_m","mom6_spread","spread_to_d2d",
      "bond_vol_m","var_m","vix_beta","oas","spread_dur"]
assert len(CH) == 29

def month_end(s):
    return s.astype("datetime64[ns]") 

# ---- base (return month t)
base = pd.read_parquet("/inputs/base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")].copy()
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[np.isfinite(base["r_exc"])][["cusip", "date", "r_exc"]]
base = base.drop_duplicates(["cusip", "date"])

# ---- chars: lagged one month; key = formation month + 1 month
ch = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CH)
ch["date"] = pd.to_datetime(ch["date"]).astype("datetime64[ns]")
ch["date"] = (ch["date"].dt.to_period("M") + 1).dt.to_timestamp("M").astype("datetime64[ns]")
ch = ch.drop_duplicates(["cusip", "date"])

ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]")
ice["date"] = (ice["date"].dt.to_period("M") + 1).dt.to_timestamp("M").astype("datetime64[ns]")
ice = ice.drop_duplicates(["cusip", "date"])

fisd = pd.read_parquet("/inputs/fisd_universe.parquet")
fisd = fisd.drop_duplicates("cusip")

df = base.merge(ch, on=["cusip", "date"], how="inner")
df = df.merge(ice, on=["cusip", "date"], how="inner")
df = df.merge(fisd, on="cusip", how="left")

# observed
ok = np.isfinite(df[CH].to_numpy(dtype="float64")).all(axis=1)
ok &= df["composite_rating"].notna().to_numpy() & df["amount_outstanding"].notna().to_numpy()
df = df[ok].copy()

# default flag
df = df[~df["in_default"].fillna(False).astype(bool)]

# OAS / duration screens
eps = 1e-9
df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25 - eps)]

# amount screens
rating = df["composite_rating"]
amt = df["amount_outstanding"]
d = df["date"]
ig = rating <= 10
thr = np.where(ig,
               np.where(d <= pd.Timestamp("2004-11-30"), 150000.0, 250000.0),
               np.where(d <= pd.Timestamp("2016-09-30"), 100000.0, 250000.0))
df = df[(amt >= thr)]

# FISD screens
ct = df["coupon_type"].isin(["F", "Z"])
off = pd.to_datetime(df["offering_date"], errors="coerce")
mat = pd.to_datetime(df["maturity"], errors="coerce")
life = (mat - off).dt.days / 365.25
life_ok = life.notna() & (life >= 1.5)
priv = df["private_placement"].fillna("N").eq("Y")
exempt = df["rule_144a"].fillna("N").eq("Y")
priv_ok = (~priv) | exempt
df = df[ct & life_ok & priv_ok].copy()

# months with > 29 eligible bonds
cnt = df.groupby("date")["cusip"].transform("count")
df = df[cnt > 29].copy()

# scaling
dts = 4.25 * df["spread_dur"] * df["oas"]
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ranking
g = df.groupby("date")
ranks = g[CH].rank(method="average")
n = g["cusip"].transform("count").to_numpy(dtype="float64")
den = (n - 1.0)
for c in CH:
    r = ranks[c].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        df[c] = np.where(den > 0, (r - 1.0) / den - 0.5, np.nan)

out = df[["cusip", "date"] + CH + ["r_exc", "scale_den", "r_dts"]].sort_values(["date", "cusip"]).reset_index(drop=True)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
