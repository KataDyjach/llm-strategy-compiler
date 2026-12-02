import numpy as np
import pandas as pd

IN = "/inputs/"
CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]


def to_ns(s):
    return pd.to_datetime(s).astype("datetime64[ns]")


# ---------------- base (return month t) ----------------
base = pd.read_parquet(IN + "base.parquet",
                       columns=["cusip", "date", "country", "ret_vw", "tret"])
base["country"] = base["country"].astype(object)
base["date"] = to_ns(base["date"])
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base = base[base["country"].notna() & (base["country"] == "USA")]
base["ret_vw"] = base["ret_vw"].astype("float64")
base["tret"] = base["tret"].astype("float64")
base["r_exc"] = base["ret_vw"] - base["tret"]
base = base[np.isfinite(base["r_exc"])]
base = base.drop_duplicates(["cusip", "date"])[["cusip", "date", "r_exc"]]
base["fdate"] = base["date"] - pd.offsets.MonthEnd(1)  # formation month (preceding month end)

# ---------------- characteristics (formation month) ----------------
ch = pd.read_parquet(IN + "chars.parquet", columns=["cusip", "date"] + CHARS)
ch["date"] = to_ns(ch["date"])
ch = ch.drop_duplicates(["cusip", "date"])
ch = ch.rename(columns={"date": "fdate"})

# ---------------- ICE universe fields (formation month) ----------------
ice = pd.read_parquet(IN + "ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = to_ns(ice["date"])
ice = ice.drop_duplicates(["cusip", "date"]).rename(columns={"date": "fdate"})

# ---------------- FISD ----------------
fisd = pd.read_parquet(IN + "fisd_universe.parquet")
fisd = fisd.drop_duplicates("cusip")
fisd["offering_date"] = to_ns(fisd["offering_date"])
fisd["maturity"] = to_ns(fisd["maturity"])

df = base.merge(ch, on=["cusip", "fdate"], how="inner")
df = df.merge(ice, on=["cusip", "fdate"], how="inner")
df = df.merge(fisd, on="cusip", how="inner")
del base, ch, ice, fisd

# ---------------- index eligibility at formation date ----------------
# fixed / zero coupon only, no private placements, no 144A
df = df[df["coupon_type"].isin(["F", "Z"])]
df = df[(df["private_placement"] != "Y") & (df["rule_144a"] != "Y")]
# issued by formation date; at least one year to maturity
df = df[df["offering_date"].notna() & (df["offering_date"] <= df["fdate"])]
df = df[df["maturity"].notna() &
        (df["maturity"] >= df["fdate"] + pd.DateOffset(years=1))]
# rating / default / size (IG: >=250mm, HY: >=100mm; amounts in $000)
rt = df["composite_rating"]
amt = df["amount_outstanding"]
df = df[rt.notna() & amt.notna() & (~df["in_default"].fillna(True).astype(bool)) & (rt < 22)]
rt = df["composite_rating"]
amt = df["amount_outstanding"]
ig = rt <= 10
df = df[(ig & (amt >= 250000)) | ((~ig) & (amt >= 100000))]

# ---------------- sample screens ----------------
df = df.dropna(subset=CHARS)
eps = 1e-12
df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25 - eps)]
for c in CHARS:
    df = df[np.isfinite(df[c])]

# ---------------- scaling (unranked lagged values) ----------------
dts = df["spread_dur"] * (df["oas"] * 100.0)  # duration x spread in percent
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---------------- cross-sectional ranks in [-0.5, 0.5] ----------------
df = df.reset_index(drop=True)
g = df.groupby("date")
n = g["cusip"].transform("count").astype("float64")
for c in CHARS:
    r = g[c].rank(method="average")
    df[c] = np.where(n > 1, (r - 1.0) / (n - 1.0).where(n > 1, 1.0) - 0.5, 0.0)

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]]
out = out.sort_values(["date", "cusip"]).reset_index(drop=True)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
