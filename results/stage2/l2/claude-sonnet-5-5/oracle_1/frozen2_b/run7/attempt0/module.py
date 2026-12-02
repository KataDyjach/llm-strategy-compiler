import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/prepared_panel.parquet"

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]


def month_end_ns(s):
    return pd.to_datetime(s).astype("datetime64[ns]")


# ---- base (return month)
base = pd.read_parquet(IN + "base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = month_end_ns(base["date"])
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base = base.drop_duplicates(["cusip", "date"])
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[np.isfinite(base["r_exc"])][["cusip", "date", "r_exc"]]
base["fdate"] = (base["date"] - pd.offsets.MonthEnd(1)).astype("datetime64[ns]")

# ---- chars (formation month = previous month)
ch = pd.read_parquet(IN + "chars.parquet", columns=["cusip", "date"] + CHARS)
ch["date"] = month_end_ns(ch["date"])
ch = ch.drop_duplicates(["cusip", "date"]).rename(columns={"date": "fdate"})
df = base.merge(ch, on=["cusip", "fdate"], how="inner")
del ch
df[CHARS] = df[CHARS].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=CHARS)

# ---- ICE eligibility fields (formation month)
ice = pd.read_parquet(IN + "ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = month_end_ns(ice["date"])
ice = ice.drop_duplicates(["cusip", "date"]).rename(columns={"date": "fdate"})
df = df.merge(ice, on=["cusip", "fdate"], how="inner")
del ice
df = df.dropna(subset=["composite_rating", "amount_outstanding"])
df = df[~df["in_default"].fillna(False).astype(bool)]

ig = df["composite_rating"] <= 10
amt = df["amount_outstanding"]
ig_min = np.where(df["date"] <= pd.Timestamp("2004-11-30"), 150000.0, 250000.0)
hy_min = np.where(df["date"] <= pd.Timestamp("2016-09-30"), 100000.0, 250000.0)
ok = np.where(ig, amt >= ig_min, amt >= hy_min)
df = df[ok]

# ---- FISD screens
fi = pd.read_parquet(IN + "fisd_universe.parquet")
fi = fi.drop_duplicates("cusip")
off = pd.to_datetime(fi["offering_date"], errors="coerce")
mat = pd.to_datetime(fi["maturity"], errors="coerce")
yrs = (mat - off).dt.days / 365.25
pp = fi["private_placement"].fillna("N").astype(str).str.upper().eq("Y")
ex = fi["rule_144a"].fillna("N").astype(str).str.upper().eq("Y")
good = fi["coupon_type"].isin(["F", "Z"]) & (yrs >= 1.5 - 1e-12) & (~pp | ex)
elig = set(fi.loc[good.fillna(False), "cusip"])
df = df[df["cusip"].isin(elig)]

# ---- OAS / duration screens (unranked)
eps = 1e-9
df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25 - eps)]

# ---- minimum bonds per month
cnt = df.groupby("date")["cusip"].transform("size")
df = df[cnt > 29].copy()

# ---- scaling
dts = 4.25 * df["spread_dur"] * df["oas"]
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---- ranking within month
g = df.groupby("date")
for c in CHARS:
    r = g[c].rank(method="average")
    mx = r.groupby(df["date"]).transform("max")
    df[c] = np.where(mx > 1, (r - 1) / (mx - 1) - 0.5, np.nan)

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]]
out = out.sort_values(["date", "cusip"]).reset_index(drop=True)
out.to_parquet(OUT, index=False)
