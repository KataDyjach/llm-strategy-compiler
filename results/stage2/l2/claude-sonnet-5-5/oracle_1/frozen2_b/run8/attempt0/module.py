import os
import numpy as np
import pandas as pd

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

def to_month_end_ns(s):
    return pd.to_datetime(s).astype("datetime64[ns]")

# ---- base
base = pd.read_parquet("/inputs/base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = to_month_end_ns(base["date"])
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")].copy()
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[base["r_exc"].notna() & np.isfinite(base["r_exc"])]
base = base.drop_duplicates(["cusip", "date"])[["cusip", "date", "r_exc"]]
base["lag"] = (base["date"].dt.to_period("M") - 1).dt.to_timestamp("M").astype("datetime64[ns]")

# ---- chars (lagged)
ch = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CHARS)
ch["date"] = to_month_end_ns(ch["date"])
ch = ch.drop_duplicates(["cusip", "date"]).rename(columns={"date": "lag"})
df = base.merge(ch, on=["cusip", "lag"], how="inner")
del ch
df = df.dropna(subset=CHARS)
for c in CHARS:
    df = df[np.isfinite(df[c])]

# OAS and duration screens (unranked)
eps = 1e-12
df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25 - eps)]

# ---- ICE eligibility (lagged)
ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = to_month_end_ns(ice["date"])
ice = ice.drop_duplicates(["cusip", "date"]).rename(columns={"date": "lag"})
df = df.merge(ice, on=["cusip", "lag"], how="inner")
del ice
df = df.dropna(subset=["composite_rating", "amount_outstanding"])
df = df[~df["in_default"].fillna(False).astype(bool)]
ig = df["composite_rating"] <= 10
thr = np.where(ig,
               np.where(df["date"] <= pd.Timestamp("2004-11-30"), 150000.0, 250000.0),
               np.where(df["date"] <= pd.Timestamp("2016-09-30"), 100000.0, 250000.0))
df = df[df["amount_outstanding"].values >= thr]

# ---- FISD
fi = pd.read_parquet("/inputs/fisd_universe.parquet")
fi = fi.drop_duplicates("cusip")
off = pd.to_datetime(fi["offering_date"], errors="coerce")
mat = pd.to_datetime(fi["maturity"], errors="coerce")
fi["tenor"] = (mat - off).dt.days / 365.25
pp = fi["private_placement"].fillna("N").eq("Y")
ex = fi["rule_144a"].fillna("N").eq("Y")
fi["ok"] = (fi["coupon_type"].isin(["F", "Z"]) & fi["tenor"].notna()
            & (fi["tenor"] >= 1.5) & (~pp | ex))
df = df.merge(fi[["cusip", "ok"]], on="cusip", how="left")
df = df[df["ok"].fillna(False).astype(bool)].drop(columns=["ok"])

# ---- months with > 29 eligible bonds
cnt = df.groupby("date")["cusip"].transform("size")
df = df[cnt > 29].copy()

# ---- scaling
df["scale_den"] = np.maximum(4.25 * df["spread_dur"] * df["oas"], 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---- ranking
g = df.groupby("date")
for c in CHARS:
    r = g[c].rank(method="average")
    mx = r.groupby(df["date"]).transform("max")
    df[c] = np.where(mx > 1, (r - 1) / (mx - 1).where(mx > 1) - 0.5, np.nan)

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]].sort_values(["date", "cusip"]).reset_index(drop=True)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
