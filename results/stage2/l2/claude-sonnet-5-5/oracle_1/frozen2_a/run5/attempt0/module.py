import numpy as np
import pandas as pd

CH = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
      "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
      "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
      "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]

def to_ns(s):
    return pd.to_datetime(s).astype("datetime64[ns]")

def main():
    base = pd.read_parquet("/inputs/base.parquet",
                           columns=["cusip", "date", "country", "ret_vw", "tret"])
    base["country"] = base["country"].astype(object)
    base["date"] = to_ns(base["date"])
    base = base[(base["date"] >= "2003-08-31") & (base["date"] <= "2020-09-30")]
    base = base[base["country"] == "USA"].drop(columns="country")
    base = base.drop_duplicates(["cusip", "date"])

    chars = pd.read_parquet("/inputs/chars.parquet", columns=["cusip", "date"] + CH)
    chars["date"] = to_ns(chars["date"]) + pd.offsets.MonthEnd(1)  # -> return month
    chars = chars.drop_duplicates(["cusip", "date"])

    ice = pd.read_parquet("/inputs/ice_universe.parquet",
                          columns=["cusip", "date", "composite_rating",
                                   "amount_outstanding", "in_default"])
    ice["form_date"] = to_ns(ice["date"])
    ice["date"] = ice["form_date"] + pd.offsets.MonthEnd(1)
    ice = ice.drop_duplicates(["cusip", "date"])

    fisd = pd.read_parquet("/inputs/fisd_universe.parquet")
    fisd["offering_date"] = pd.to_datetime(fisd["offering_date"], errors="coerce")
    fisd["maturity"] = pd.to_datetime(fisd["maturity"], errors="coerce")
    fisd = fisd.drop_duplicates("cusip")

    df = base.merge(chars, on=["cusip", "date"], how="inner")
    df = df.merge(ice, on=["cusip", "date"], how="inner")
    df = df.merge(fisd, on="cusip", how="left")

    df["r_exc"] = df["ret_vw"].astype(float) - df["tret"].astype(float)
    df = df[df["r_exc"].notna()]
    df = df.dropna(subset=CH)

    # index universe reconstruction at formation date
    fd = df["form_date"]
    rt = df["composite_rating"]
    ig = rt <= 10
    hy = (rt >= 11) & (rt <= 21)
    amt = df["amount_outstanding"]
    size_ok = (ig & (amt >= 250000)) | (hy & (amt >= 100000))
    mat_ok = df["maturity"] >= (fd + pd.DateOffset(years=1))
    term_ok = (~ig) | ((df["maturity"] - df["offering_date"]).dt.days >= 540)
    off_ok = df["offering_date"].notna() & (df["offering_date"] <= fd)
    keep = (size_ok & mat_ok & term_ok & off_ok
            & (df["coupon_type"] == "F")
            & (df["private_placement"] != "Y")
            & (~df["in_default"].fillna(True).astype(bool)))
    df = df[keep]

    # OAS / duration screens on unranked values
    eps = 1e-9
    df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps)
            & (df["spread_dur"] >= 0.25 - eps)].copy()

    # DtS in (duration x OAS in percent)
    dts = df["spread_dur"] * df["oas"] * 100.0
    df["scale_den"] = np.maximum(dts, 0.25)
    df["r_dts"] = df["r_exc"] / df["scale_den"]

    # centred cross-sectional ranks
    g = df.groupby("date")
    n = g["cusip"].transform("count").astype(float)
    for c in CH:
        r = g[c].rank(method="average")
        df[c] = np.where(n > 1, (r - 1.0) / (n - 1.0).where(n > 1, 1.0) - 0.5, 0.0)

    out = df[["cusip", "date"] + CH + ["r_exc", "scale_den", "r_dts"]]
    out = out.sort_values(["date", "cusip"]).reset_index(drop=True)
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/prepared_panel.parquet", index=False)

main()
