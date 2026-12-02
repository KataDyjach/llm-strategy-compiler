import numpy as np
import pandas as pd

IN = "/inputs/"
CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

ME = pd.offsets.MonthEnd(1)


def to_ns(s):
    return pd.to_datetime(s).astype("datetime64[ns]")


# ---------------- returns (return month = date) ----------------
base = pd.read_parquet(IN + "base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
base["date"] = to_ns(base["date"])
base = base[(base["date"] >= "2003-08-01") & (base["date"] <= "2020-09-30")]
base = base.drop_duplicates(["cusip", "date"])
base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
base = base[np.isfinite(base["r_exc"])][["cusip", "date", "r_exc"]]

# ---------------- lagged characteristics: formation month -> return month ----------------
ch = pd.read_parquet(IN + "chars.parquet", columns=["cusip", "date"] + CHARS)
ch["date"] = to_ns(ch["date"])
ch = ch.drop_duplicates(["cusip", "date"])
ch["form_date"] = ch["date"]
ch["date"] = (ch["date"] + ME).astype("datetime64[ns]")  # return month
ch = ch[(ch["date"] >= "2003-08-01") & (ch["date"] <= "2020-09-30")]

# ---------------- ICE universe fields (formation month) ----------------
ice = pd.read_parquet(IN + "ice_universe.parquet",
                      columns=["cusip", "date", "composite_rating", "amount_outstanding", "in_default"])
ice["date"] = to_ns(ice["date"])
ice = ice.drop_duplicates(["cusip", "date"])
ice["date"] = (ice["date"] + ME).astype("datetime64[ns]")

fisd = pd.read_parquet(IN + "fisd_universe.parquet",
                       columns=["cusip", "coupon_type", "offering_date", "maturity",
                                "private_placement", "rule_144a"])
fisd = fisd.drop_duplicates("cusip")
fisd["offering_date"] = pd.to_datetime(fisd["offering_date"], errors="coerce").astype("datetime64[ns]")
fisd["maturity"] = pd.to_datetime(fisd["maturity"], errors="coerce").astype("datetime64[ns]")

df = base.merge(ch, on=["cusip", "date"], how="inner")
df = df.merge(ice, on=["cusip", "date"], how="inner")
df = df.merge(fisd, on="cusip", how="inner")
del base, ch, ice, fisd

# ---------------- index eligibility at formation ----------------
form = df["form_date"]
ok = df["coupon_type"].isin(["F", "Z"])
ok &= df["private_placement"].ne("Y")
ok &= df["offering_date"].notna() & (df["offering_date"] <= form)
ok &= df["maturity"].notna() & (df["maturity"] >= (form + pd.DateOffset(years=1)))
ok &= ~df["in_default"].fillna(True).astype(bool)
rt = df["composite_rating"]
ig = rt <= 10
amt = df["amount_outstanding"]
ok &= rt.notna() & amt.notna() & ((ig & (amt >= 250000)) | (~ig & (amt >= 100000)))
df = df[ok]

# ---------------- data requirements & screens ----------------
df = df.dropna(subset=CHARS + ["r_exc"])
eps = 1e-9
df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25 - eps)]

# DtS = spread duration x OAS in percent (1% = 1), floored at 0.25
dts = df["spread_dur"] * df["oas"] * 100.0
df["scale_den"] = np.maximum(dts, 0.25)
df["r_dts"] = df["r_exc"] / df["scale_den"]

# ---------------- cross-sectional ranks in [-0.5, 0.5] ----------------
g = df.groupby("date", sort=False)
for c in CHARS:
    r = g[c].rank(method="average")
    n = g[c].transform("count")
    df[c] = np.where(n > 1, (r - 1.0) / (n - 1.0) - 0.5, 0.0)

out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]]
out = out.sort_values(["date", "cusip"]).reset_index(drop=True)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/prepared_panel.parquet", index=False)
