import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/prepared_panel.parquet"

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

# ---------------- load ----------------
chars = pd.read_parquet(IN + "chars.parquet", columns=["cusip", "date"] + CHARS)
chars["date"] = pd.to_datetime(chars["date"]).astype("datetime64[ns]")
chars = chars.rename(columns={"date": "fdate"})
# formation month -> return month
chars["date"] = (chars["fdate"] + pd.offsets.MonthEnd(1)).astype("datetime64[ns]")
chars = chars[(chars["date"] >= "2003-08-01") & (chars["date"] <= "2020-09-30")]

base = pd.read_parquet(IN + "base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[["cusip", "date", "r_exc"]].dropna(subset=["r_exc"])
base = base[np.isfinite(base["r_exc"])]

fisd = pd.read_parquet(IN + "fisd_universe.parquet")
fisd = fisd.drop_duplicates("cusip", keep="first")
fisd["offering_date"] = pd.to_datetime(fisd["offering_date"], errors="coerce").astype("datetime64[ns]")
fisd["maturity"] = pd.to_datetime(fisd["maturity"], errors="coerce").astype("datetime64[ns]")

ice = pd.read_parquet(IN + "ice_universe.parquet")
ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]")
ice["lockout_date"] = pd.to_datetime(ice["lockout_date"]).astype("datetime64[ns]")
ice = ice.rename(columns={"date": "fdate"})

# ---------------- merge ----------------
df = chars.merge(base, on=["cusip", "date"], how="inner")
df = df.merge(ice, on=["cusip", "fdate"], how="inner")
df = df.merge(fisd, on="cusip", how="inner")
del chars, base, ice, fisd

# ---------------- index universe (C0A0 + H0A0) at the formation month ----------------
f = df["fdate"]
rating = df["composite_rating"]
ig = rating <= 10
amt_ok = np.where(ig, df["amount_outstanding"] >= 250_000, df["amount_outstanding"] >= 100_000)
univ = (
    (df["coupon_type"] == "F")                          # fixed-rate, no zeros
    & (df["private_placement"] != "Y")
    & (df["rule_144a"] != "Y")
    & df["offering_date"].notna() & (df["offering_date"] <= f)
    & df["maturity"].notna() & (df["maturity"] >= f + pd.DateOffset(years=1))
    & rating.notna() & (rating >= 1) & (rating <= 21)
    & (~df["in_default"].fillna(True).astype(bool))
    & df["amount_outstanding"].notna() & amt_ok
    & (df["lockout_date"].isna() | (df["lockout_date"] <= f))
)
df = df[univ]

# ---------------- sample screens ----------------
df = df.dropna(subset=CHARS)
df = df[np.isfinite(df[CHARS]).all(axis=1)]
df = df[(df["oas"] >= 0.005 - 1e-12) & (df["oas"] <= 0.20 + 1e-12) & (df["spread_dur"] >= 0.25)]

# ---------------- scaling (uses unranked lagged values) ----------------
dts = df["spread_dur"] * df["oas"] * 100.0   # duration x spread in percent
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---------------- cross-sectional ranks in [-0.5, 0.5] ----------------
g = df.groupby("date", sort=False)
n = g["cusip"].transform("size").astype(float)
for c in CHARS:
    r = g[c].rank(method="average")
    df[c] = np.where(n > 1, (r - 1.0) / (n - 1.0) - 0.5, 0.0)

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]]
out = out.sort_values(["date", "cusip"]).reset_index(drop=True)
out["cusip"] = out["cusip"].astype(str)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet(OUT, index=False)
