import numpy as np
import pandas as pd

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

# ---------- base ----------
base = pd.read_parquet("/inputs/base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base = base.drop_duplicates(["cusip", "date"])
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[base["r_exc"].notna()][["cusip", "date", "r_exc"]]
base["fdate"] = (base["date"] - pd.offsets.MonthEnd(1)).astype("datetime64[ns]")

# ---------- chars (lagged) ----------
ch = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CHARS)
ch["date"] = pd.to_datetime(ch["date"]).astype("datetime64[ns]")
ch = ch.drop_duplicates(["cusip", "date"]).rename(columns={"date": "fdate"})
df = base.merge(ch, on=["cusip", "fdate"], how="inner")
del ch, base

# ---------- ICE ----------
ice = pd.read_parquet("/inputs/ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]")
ice = ice.drop_duplicates(["cusip", "date"]).rename(columns={"date": "fdate"})
df = df.merge(ice, on=["cusip", "fdate"], how="inner")
del ice

# ---------- FISD ----------
fisd = pd.read_parquet("/inputs/fisd_universe.parquet")
fisd = fisd[fisd["cusip"].isin(df["cusip"].unique())].drop_duplicates("cusip")


def parse_dates(s):
    out = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    bad = out.isna() & s.notna()
    if bad.any():
        vals = []
        for v in s[bad]:
            try:
                vals.append(np.datetime64(str(v)[:10], "D"))
            except Exception:
                vals.append(np.datetime64("NaT"))
        # compute day numbers directly for out-of-range dates
        days = pd.Series(np.array(vals, dtype="datetime64[D]").astype("int64").astype("float64"),
                         index=s[bad].index)
        days[np.array(vals, dtype="datetime64[D]").astype("int64") == np.iinfo("int64").min] = np.nan
    else:
        days = None
    d = pd.Series(out.values.astype("datetime64[D]").astype("int64").astype("float64"), index=s.index)
    d[out.isna().values] = np.nan
    if days is not None:
        d.loc[days.index] = days
    return d


fisd["off_d"] = parse_dates(fisd["offering_date"])
fisd["mat_d"] = parse_dates(fisd["maturity"])
fisd["yrs"] = (fisd["mat_d"] - fisd["off_d"]) / 365.25
pp = fisd["private_placement"].eq("Y")
ex = fisd["rule_144a"].eq("Y")
fisd["fisd_ok"] = (fisd["coupon_type"].isin(["F", "Z"]) & (fisd["yrs"] >= 1.5) & (~pp | ex))
df = df.merge(fisd[["cusip", "fisd_ok"]], on="cusip", how="left")
df["fisd_ok"] = df["fisd_ok"].fillna(False).astype(bool)

# ---------- screens ----------
m = df["fisd_ok"]
m &= df[CHARS].notna().all(axis=1)
m &= df["composite_rating"].notna() & df["amount_outstanding"].notna()
m &= ~df["in_default"].fillna(False).astype(bool)
eps = 1e-12
m &= (df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps)
m &= df["spread_dur"] >= 0.25 - eps

ig = df["composite_rating"] <= 10
amt = df["amount_outstanding"]
ig_min = np.where(df["date"] <= pd.Timestamp("2004-11-30"), 150000.0, 250000.0)
hy_min = np.where(df["date"] <= pd.Timestamp("2016-09-30"), 100000.0, 250000.0)
m &= np.where(ig, amt >= ig_min, amt >= hy_min)
df = df[m].copy()

# months with more than 29 eligible
cnt = df.groupby("date")["cusip"].transform("size")
df = df[cnt > 29].copy()

# ---------- scaling ----------
dts = 4.25 * df["spread_dur"] * df["oas"]
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---------- ranking ----------
g = df.groupby("date")
for c in CHARS:
    r = g[c].rank(method="average")
    mx = r.groupby(df["date"]).transform("max")
    df[c] = (r - 1.0) / (mx - 1.0) - 0.5

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]]
out = out.sort_values(["date", "cusip"]).reset_index(drop=True)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
