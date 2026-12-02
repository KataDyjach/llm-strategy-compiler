import numpy as np
import pandas as pd

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]


def mkey(s):
    s = pd.to_datetime(s).astype("datetime64[ns]")
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


# ---------------- base ----------------
base = pd.read_parquet("/inputs/base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")].copy()
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[np.isfinite(base["r_exc"])]
base = base.drop_duplicates(["cusip", "date"], keep="first")
base["k"] = mkey(base["date"])
base = base[["cusip", "date", "k", "r_exc"]]

# ---------------- lagged characteristics ----------------
ch = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CHARS)
ch["k"] = mkey(ch["date"]) + 1  # return-month key
ch = ch.drop(columns="date").drop_duplicates(["cusip", "k"], keep="first")
df = base.merge(ch, on=["cusip", "k"], how="inner")
del ch
df[CHARS] = df[CHARS].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=CHARS)

# OAS and duration screens (unranked)
eps = 1e-12
df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25)]

# ---------------- ICE eligibility ----------------
ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["k"] = mkey(ice["date"]) + 1
ice = ice.drop(columns="date").drop_duplicates(["cusip", "k"], keep="first")
df = df.merge(ice, on=["cusip", "k"], how="inner")
del ice
df = df.dropna(subset=["composite_rating", "amount_outstanding"])
df = df[~df["in_default"].fillna(False).astype(bool)]
ig = df["composite_rating"] <= 10
d = df["date"]
thr = np.where(ig,
               np.where(d <= pd.Timestamp("2004-11-30"), 150000.0, 250000.0),
               np.where(d <= pd.Timestamp("2016-09-30"), 100000.0, 250000.0))
df = df[df["amount_outstanding"].values >= thr]

# ---------------- FISD ----------------
fi = pd.read_parquet("/inputs/fisd_universe.parquet")
fi = fi.drop_duplicates("cusip", keep="first")
off = pd.to_datetime(fi["offering_date"], errors="coerce")
mat = pd.to_datetime(fi["maturity"], errors="coerce")
yrs = (mat - off).dt.days / 365.25
ok_type = fi["coupon_type"].isin(["F", "Z"])
ok_life = (yrs >= 1.5).fillna(False)
pp = fi["private_placement"].fillna("N") == "Y"
ex = fi["rule_144a"].fillna("N") == "Y"
ok_pp = (~pp) | ex
fi["fisd_ok"] = (ok_type & ok_life & ok_pp).values
df = df.merge(fi[["cusip", "fisd_ok"]], on="cusip", how="left")
df = df[df["fisd_ok"].fillna(False).astype(bool)]

# ---------------- months with > 29 bonds ----------------
cnt = df.groupby("date")["cusip"].transform("size")
df = df[cnt > 29].copy()

# ---------------- scaling ----------------
dts = 4.25 * df["spread_dur"] * df["oas"]
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---------------- ranking ----------------
g = df.groupby("date")
ranked = {}
for c in CHARS:
    r = g[c].rank(method="average")
    mx = r.groupby(df["date"]).transform("max")
    val = (r - 1) / (mx - 1) - 0.5
    ranked[c] = val.where(mx > 1)
rk = pd.DataFrame(ranked, index=df.index)

out = pd.concat([df[["cusip", "date"]], rk, df[["r_exc", "scale_den", "r_dts"]]], axis=1)
out = out.sort_values(["date", "cusip"]).reset_index(drop=True)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
