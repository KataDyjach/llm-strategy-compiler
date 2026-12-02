import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/prepared_panel.parquet"

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

# ---------- base: returns ----------
base = pd.read_parquet(IN + "base.parquet", columns=["cusip", "date", "ret_vw", "tret", "ret_type"])
base["ret_type"] = base["ret_type"].astype(object)
base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base = base[base["ret_type"] != "trad_in_def"]
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[np.isfinite(base["r_exc"])]
base["form"] = base["date"] - pd.offsets.MonthEnd(1)
base = base[["cusip", "date", "form", "r_exc"]].drop_duplicates(["cusip", "date"])

# ---------- characteristics (formation month) ----------
ch = pd.read_parquet(IN + "chars.parquet", columns=["cusip", "date"] + CHARS)
ch["date"] = pd.to_datetime(ch["date"]).astype("datetime64[ns]")
ch = ch.rename(columns={"date": "form"}).drop_duplicates(["cusip", "form"])

# ---------- ICE universe (formation month) ----------
ice = pd.read_parquet(IN + "ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]")
ice = ice.rename(columns={"date": "form"}).drop_duplicates(["cusip", "form"])

fisd = pd.read_parquet(IN + "fisd_universe.parquet")
fisd = fisd.drop_duplicates("cusip")
fisd["offering_date"] = pd.to_datetime(fisd["offering_date"], errors="coerce").astype("datetime64[ns]")
fisd["maturity"] = pd.to_datetime(fisd["maturity"], errors="coerce").astype("datetime64[ns]")

df = base.merge(ch, on=["cusip", "form"], how="inner")
df = df.merge(ice, on=["cusip", "form"], how="inner")
df = df.merge(fisd, on="cusip", how="inner")

# ---------- index eligibility at formation ----------
ok = df["coupon_type"].eq("F")
ok &= ~(df["private_placement"].eq("Y") & ~df["rule_144a"].eq("Y"))
ok &= df["amount_outstanding"].ge(250000)
ok &= df["in_default"].eq(False) & df["composite_rating"].notna() & df["composite_rating"].lt(22)
ok &= df["offering_date"].notna() & df["maturity"].notna()
ok &= df["offering_date"] <= df["form"]
ok &= df["maturity"] >= (df["form"] + pd.DateOffset(years=1))
ig = df["composite_rating"] <= 10
orig_ok = df["maturity"] >= (df["offering_date"] + pd.DateOffset(months=18))
ok &= (~ig) | orig_ok
df = df[ok]

# ---------- characteristic completeness and screens ----------
df = df.dropna(subset=CHARS)
df = df[np.isfinite(df[CHARS].to_numpy(dtype="float64")).all(axis=1)]
eps = 1e-12
df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25 - eps)]

# ---------- scaling ----------
dts = df["spread_dur"] * df["oas"] * 100.0  # duration x spread in percentage points
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---------- cross-sectional ranking ----------
df = df.sort_values(["date", "cusip"]).reset_index(drop=True)
g = df.groupby("date")
n = g["cusip"].transform("count").astype("float64")
den = (n - 1).where(n > 1, np.nan)
for c in CHARS:
    r = g[c].rank(method="average")
    df[c] = ((r - 1) / den - 0.5).fillna(0.0)

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]].reset_index(drop=True)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet(OUT, index=False)
