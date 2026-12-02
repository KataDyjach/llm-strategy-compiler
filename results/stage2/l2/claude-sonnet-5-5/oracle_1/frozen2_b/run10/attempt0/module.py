import numpy as np
import pandas as pd

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]


def to_ns(s):
    return pd.to_datetime(s).astype("datetime64[ns]")


# ---- base: return month
base = pd.read_parquet("/inputs/base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = to_ns(base["date"])
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[base["r_exc"].notna()].drop(columns=["ret_vw", "tret"])
base = base.drop_duplicates(["cusip", "date"])
base["fdate"] = to_ns(base["date"] - pd.offsets.MonthEnd(1))

# ---- lagged characteristics
ch = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CHARS)
ch["date"] = to_ns(ch["date"])
ch = ch.rename(columns={"date": "fdate"}).drop_duplicates(["cusip", "fdate"])
df = base.merge(ch, on=["cusip", "fdate"], how="inner")
del ch, base
df = df.dropna(subset=CHARS)
df = df[(df["oas"] >= 0.005 - 1e-12) & (df["oas"] <= 0.20 + 1e-12) & (df["spread_dur"] >= 0.25)]

# ---- ICE eligibility fields (formation month)
ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = to_ns(ice["date"])
ice = ice.rename(columns={"date": "fdate"}).drop_duplicates(["cusip", "fdate"])
df = df.merge(ice, on=["cusip", "fdate"], how="inner")
del ice
df = df[df["composite_rating"].notna() & df["amount_outstanding"].notna()]
df = df[~df["in_default"].fillna(False).astype(bool)]

ym = df["date"].dt.year * 100 + df["date"].dt.month
ig = df["composite_rating"] <= 10
thr = np.where(ig,
               np.where(ym <= 200411, 150000.0, 250000.0),
               np.where(ym <= 201609, 100000.0, 250000.0))
df = df[(df["amount_outstanding"].values >= thr)]

# ---- FISD
fi = pd.read_parquet("/inputs/fisd_universe.parquet")
fi = fi.drop_duplicates("cusip")
off = pd.to_datetime(fi["offering_date"], errors="coerce")
mat = pd.to_datetime(fi["maturity"], errors="coerce")
yrs = (mat - off).dt.days / 365.25
ok = fi["coupon_type"].isin(["F", "Z"]) & (yrs >= 1.5)
priv = fi["private_placement"].fillna("N").eq("Y")
exempt = fi["rule_144a"].fillna("N").eq("Y")
ok = ok & (~priv | exempt)
good = set(fi.loc[ok.fillna(False), "cusip"])
df = df[df["cusip"].isin(good)]

# ---- min month size
cnt = df.groupby("date")["cusip"].transform("size")
df = df[cnt > 29].copy()

# ---- scaling
dts = 4.25 * df["spread_dur"] * df["oas"]
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---- ranking
g = df.groupby("date")
for c in CHARS:
    r = g[c].rank(method="average")
    mx = r.groupby(df["date"]).transform("max")
    denom = (mx - 1).where(mx > 1)
    df[c] = (r - 1) / denom - 0.5

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]].sort_values(["date", "cusip"])
out = out.reset_index(drop=True)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
