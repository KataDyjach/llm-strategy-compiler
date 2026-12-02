import numpy as np
import pandas as pd

IN = "/inputs/"
CH = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
      "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
      "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
      "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
assert len(CH) == 29

ME = pd.offsets.MonthEnd(1)

def norm_date(s):
    return pd.to_datetime(s).astype("datetime64[ns]").dt.normalize()

# ---- characteristics (formation month) -> return month
chars = pd.read_parquet(IN + "chars.parquet", columns=["cusip", "date"] + CH)
chars["date"] = norm_date(chars["date"])
chars = chars.drop_duplicates(["cusip", "date"])
chars["form_date"] = chars["date"]
chars["date"] = (chars["date"] + ME).astype("datetime64[ns]")
chars = chars[(chars["date"] >= "2003-08-01") & (chars["date"] <= "2020-09-30")]

# ---- base returns (return month)
base = pd.read_parquet(IN + "base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = norm_date(base["date"])
base = base.drop_duplicates(["cusip", "date"])
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[["cusip", "date", "r_exc"]]

# ---- ICE universe data (formation month -> return month)
ice = pd.read_parquet(IN + "ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = (norm_date(ice["date"]) + ME).astype("datetime64[ns]")
ice = ice.drop_duplicates(["cusip", "date"])

# ---- FISD
fisd = pd.read_parquet(IN + "fisd_universe.parquet",
                       columns=["cusip", "coupon_type", "offering_date", "maturity", "private_placement"])
fisd = fisd.drop_duplicates("cusip")
fisd["offering_date"] = pd.to_datetime(fisd["offering_date"], errors="coerce").astype("datetime64[ns]")
fisd["maturity"] = pd.to_datetime(fisd["maturity"], errors="coerce").astype("datetime64[ns]")

df = chars.merge(base, on=["cusip", "date"], how="inner")
df = df.merge(ice, on=["cusip", "date"], how="inner")
df = df.merge(fisd, on="cusip", how="inner")

# ---- universe reconstruction as of formation month end
fd = df["form_date"]
rt = df["composite_rating"]
amt = df["amount_outstanding"]
ig = rt <= 10
size_ok = np.where(ig, amt >= 250000, amt >= 100000)
univ = (
    df["coupon_type"].isin(["F", "Z"])
    & (df["private_placement"] != "Y")
    & df["offering_date"].notna() & (df["offering_date"] <= fd)
    & df["maturity"].notna() & (df["maturity"] >= fd + pd.DateOffset(years=1))
    & rt.notna() & (rt >= 1) & (rt <= 21)
    & (~df["in_default"].fillna(True).astype(bool))
    & amt.notna() & size_ok
)
df = df[univ]

# ---- sample requirements
df = df[df["r_exc"].notna()]
df = df.dropna(subset=CH)
df = df[(df["oas"] >= 0.005) & (df["oas"] <= 0.20) & (df["spread_dur"] >= 0.25)]
df = df[np.isfinite(df[CH].to_numpy()).all(axis=1)]

# ---- scaling (lagged unranked values); DtS in percent-years
dts = df["spread_dur"] * df["oas"] * 100.0
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---- cross-sectional ranks in [-0.5, 0.5]
g = df.groupby("date")
n = g["cusip"].transform("size").astype(float)
den = (n - 1.0).where(n > 1, 1.0)
for c in CH:
    r = g[c].rank(method="average")
    df[c] = np.where(n > 1, (r - 1.0) / den - 0.5, 0.0)

out = df[["cusip", "date"] + CH + ["r_exc", "scale_den", "r_dts"]].sort_values(["date", "cusip"]).reset_index(drop=True)
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
