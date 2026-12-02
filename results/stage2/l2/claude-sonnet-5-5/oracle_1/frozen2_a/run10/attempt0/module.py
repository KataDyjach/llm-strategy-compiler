import numpy as np
import pandas as pd

CH = ["age","coupon","fce_val","bp","dte","mom6_eq","ep","mcap","eq_vol","firm_debt",
      "mom6_m","mom6_ind","mom6_rat","bk_lev","mkt_lev","turn_vol","op_lev","prof",
      "prof_chg","rating","d2d","bond_skew_m","mom6_spread","spread_to_d2d",
      "bond_vol_m","var_m","vix_beta","oas","spread_dur"]

# ---- load
base = pd.read_parquet("/inputs/base.parquet", columns=["cusip","date","ret_vw","tret"])
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base = base.drop_duplicates(["cusip","date"])

ch = pd.read_parquet("/inputs/chars.parquet", columns=["cusip","date"] + CH)
ch["date"] = pd.to_datetime(ch["date"]).astype("datetime64[ns]")
ch = ch.drop_duplicates(["cusip","date"])
ch = ch.rename(columns={"date": "fdate"})
ch["date"] = (ch["fdate"] + pd.offsets.MonthEnd(1)).astype("datetime64[ns]")

ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip","date","composite_rating","amount_outstanding","in_default"])
ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]")
ice = ice.drop_duplicates(["cusip","date"]).rename(columns={"date": "fdate"})

fisd = pd.read_parquet("/inputs/fisd_universe.parquet",
                       columns=["cusip","coupon_type","offering_date","maturity",
                                "private_placement","rule_144a"])
fisd = fisd.drop_duplicates("cusip")
fisd["offering_date"] = pd.to_datetime(fisd["offering_date"], errors="coerce").astype("datetime64[ns]")
fisd["maturity"] = pd.to_datetime(fisd["maturity"], errors="coerce").astype("datetime64[ns]")

# ---- merge
df = base.merge(ch, on=["cusip","date"], how="inner")
df = df.merge(ice, on=["cusip","fdate"], how="inner")
df = df.merge(fisd, on="cusip", how="inner")

# ---- index universe reconstruction (formation month = fdate)
fd = df["fdate"]
ok = df["coupon_type"].eq("F")
ok &= ~df["private_placement"].eq("Y")
ok &= ~df["rule_144a"].eq("Y")
ok &= df["maturity"].notna()
ok &= df["maturity"] >= (fd + pd.DateOffset(years=1))
orig_ok = df["offering_date"].isna() | (df["maturity"] >= (df["offering_date"] + pd.DateOffset(months=18)))
ok &= orig_ok
ok &= ~df["in_default"].fillna(True).astype(bool)
rt = df["composite_rating"]
ok &= rt.notna() & (rt <= 21)
min_amt = np.where(rt <= 10, 250000.0, 100000.0)
ok &= df["amount_outstanding"].notna() & (df["amount_outstanding"] >= min_amt)
df = df[ok].copy()

# ---- returns and screens
df["r_exc"] = df["ret_vw"].astype(float) - df["tret"].astype(float)
df = df[df["r_exc"].notna() & np.isfinite(df["r_exc"])]
df = df.dropna(subset=CH)
df = df[np.isfinite(df[CH].to_numpy()).all(axis=1)]
eps = 1e-9
df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25 - eps)]

# ---- scaling (unranked lagged values; DtS = duration * spread in percent)
dts = df["spread_dur"] * df["oas"] * 100.0
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---- centred cross-sectional ranks
g = df.groupby("date")
n = g["cusip"].transform("count").to_numpy().astype(float)
for c in CH:
    r = g[c].rank(method="average").to_numpy()
    df[c] = np.where(n > 1, (r - 1.0) / np.maximum(n - 1.0, 1.0) - 0.5, 0.0)

out = df[["cusip","date"] + CH + ["r_exc","scale_den","r_dts"]]
out = out.sort_values(["date","cusip"]).reset_index(drop=True)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
