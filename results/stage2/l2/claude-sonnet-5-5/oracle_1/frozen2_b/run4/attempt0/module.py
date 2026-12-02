import numpy as np
import pandas as pd

CH = ["age","coupon","fce_val","bp","dte","mom6_eq","ep","mcap","eq_vol","firm_debt",
      "mom6_m","mom6_ind","mom6_rat","bk_lev","mkt_lev","turn_vol","op_lev","prof",
      "prof_chg","rating","d2d","bond_skew_m","mom6_spread","spread_to_d2d",
      "bond_vol_m","var_m","vix_beta","oas","spread_dur"]

base = pd.read_parquet("/inputs/base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")].copy()
base = base.drop_duplicates(["cusip", "date"])
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[np.isfinite(base["r_exc"])]
base["ldate"] = (base["date"] - pd.offsets.MonthEnd(1)).astype("datetime64[ns]")
base = base[["cusip", "date", "ldate", "r_exc"]]

chars = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CH)
chars["date"] = pd.to_datetime(chars["date"]).astype("datetime64[ns]")
chars = chars.drop_duplicates(["cusip", "date"]).rename(columns={"date": "ldate"})
chars[CH] = chars[CH].replace([np.inf, -np.inf], np.nan)

df = base.merge(chars, on=["cusip", "ldate"], how="inner")
del chars, base
df = df.dropna(subset=CH)

ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]")
ice = ice.drop_duplicates(["cusip", "date"]).rename(columns={"date": "ldate"})
df = df.merge(ice, on=["cusip", "ldate"], how="inner")
del ice
df = df.dropna(subset=["composite_rating", "amount_outstanding"])
df = df[~df["in_default"].fillna(False).astype(bool)]

fisd = pd.read_parquet("/inputs/fisd_universe.parquet")
fisd = fisd.drop_duplicates("cusip")
df = df.merge(fisd, on="cusip", how="left")
del fisd

# OAS / duration screens
df = df[(df["oas"] >= 0.005 - 1e-12) & (df["oas"] <= 0.20 + 1e-12) & (df["spread_dur"] >= 0.25)]

# size screens
ig = df["composite_rating"] <= 10
d = df["date"]
amt = df["amount_outstanding"]
ig_ok = ig & np.where(d <= pd.Timestamp("2004-11-30"), amt >= 150000, amt >= 250000)
hy_ok = (~ig) & np.where(d <= pd.Timestamp("2016-09-30"), amt >= 100000, amt >= 250000)
df = df[ig_ok | hy_ok]

# FISD screens
off = pd.to_datetime(df["offering_date"], errors="coerce")
mat = pd.to_datetime(df["maturity"], errors="coerce")
yrs = (mat - off).dt.days / 365.25
ok = df["coupon_type"].isin(["F", "Z"]) & (yrs >= 1.5)
priv = (df["private_placement"] == "Y") & ~(df["rule_144a"] == "Y")
df = df[ok.values & ~priv.values]

# months with more than 29 eligible bonds
cnt = df.groupby("date")["cusip"].transform("size")
df = df[cnt > 29].copy()

df["scale_den"] = np.maximum(4.25 * df["spread_dur"] * df["oas"], 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

g = df.groupby("date")
for c in CH:
    r = g[c].rank(method="average")
    mx = r.groupby(df["date"]).transform("max")
    df[c] = np.where(mx > 1, (r - 1) / (mx - 1) - 0.5, np.nan)

out = df[["cusip", "date"] + CH + ["r_exc", "scale_den", "r_dts"]].sort_values(["date", "cusip"]).reset_index(drop=True)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
