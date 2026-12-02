import numpy as np
import pandas as pd

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

def me(s):
    return pd.to_datetime(s).astype("datetime64[ns]")

# ---- load
base = pd.read_parquet("/inputs/base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = me(base["date"])
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[np.isfinite(base["r_exc"])][["cusip", "date", "r_exc"]]

chars = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CHARS)
chars["date"] = me(chars["date"])
chars = chars[(chars["date"] >= "2003-07-01") & (chars["date"] <= "2020-08-31")]
chars = chars.rename(columns={"date": "fdate"})
chars["date"] = chars["fdate"] + pd.offsets.MonthEnd(1)

ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = me(ice["date"])
ice = ice.rename(columns={"date": "fdate"})

fisd = pd.read_parquet("/inputs/fisd_universe.parquet")
fisd = fisd.drop_duplicates("cusip")
fisd["offering_date"] = pd.to_datetime(fisd["offering_date"], errors="coerce").astype("datetime64[ns]")
fisd["maturity"] = pd.to_datetime(fisd["maturity"], errors="coerce").astype("datetime64[ns]")

# ---- merge
df = chars.merge(ice, on=["cusip", "fdate"], how="inner")
df = df.merge(fisd, on="cusip", how="inner")
df = df.merge(base, on=["cusip", "date"], how="inner")

# ---- index universe reconstruction (formation-month information)
fd = df["fdate"]
rat = df["composite_rating"]
ok = df["coupon_type"].isin(["F", "Z"])
ok &= df["amount_outstanding"] >= 250000.0                 # $250m minimum (thousands)
ok &= ~df["in_default"].fillna(True).astype(bool)
ok &= rat.notna() & (rat < 22)
ok &= df["offering_date"].notna() & df["maturity"].notna()
ok &= df["offering_date"] <= fd                            # issued/settled by formation
ok &= df["maturity"] >= (fd + pd.DateOffset(years=1))      # >= 1 year remaining
ok &= df["maturity"] >= (df["offering_date"] + pd.DateOffset(months=18))  # >=18m original
# private placements excluded unless 144A; 144A only in HY (IG 144A lacks known reg rights)
pp = df["private_placement"].eq("Y")
a144 = df["rule_144a"].eq("Y")
ok &= ~(pp & ~a144)
ok &= ~(a144 & (rat <= 10))
df = df[ok]

# ---- characteristic completeness and screens
arr = df[CHARS].to_numpy(dtype="float64")
df = df[np.isfinite(arr).all(axis=1)]
df = df[(df["oas"] >= 0.005) & (df["oas"] <= 0.20) & (df["spread_dur"] >= 0.25)]
df = df[np.isfinite(df["r_exc"])]

# ---- scaling (DtS = duration x spread in percentage points)
dts = df["spread_dur"] * df["oas"] * 100.0
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---- cross-sectional ranks in [-0.5, 0.5]
df = df.reset_index(drop=True)
g = df.groupby("date")
n = g["cusip"].transform("size").to_numpy(dtype="float64")
for c in CHARS:
    r = g[c].rank(method="average").to_numpy(dtype="float64")
    denom = np.where(n > 1, n - 1, 1.0)
    df[c] = np.where(n > 1, (r - 1.0) / denom - 0.5, 0.0)

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]].sort_values(["date", "cusip"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
