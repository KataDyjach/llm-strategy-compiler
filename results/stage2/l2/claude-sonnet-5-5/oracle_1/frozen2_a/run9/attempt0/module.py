import numpy as np
import pandas as pd

IN = "/inputs/"
CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
assert len(CHARS) == 29


def main():
    # ---- characteristics, lagged: formation month t-1 -> return month t
    ch = pd.read_parquet(IN + "chars.parquet", columns=["cusip", "date"] + CHARS)
    ch["date"] = pd.to_datetime(ch["date"]).astype("datetime64[ns]")
    ch = ch[(ch["date"] >= "2003-07-31") & (ch["date"] <= "2020-08-31")]
    ch[CHARS] = ch[CHARS].replace([np.inf, -np.inf], np.nan)
    ch = ch.drop_duplicates(["cusip", "date"])
    ch["date"] = (ch["date"] + pd.offsets.MonthEnd(1)).astype("datetime64[ns]")  # return month

    # ---- ICE universe fields (formation month -> return month)
    ice = pd.read_parquet(IN + "ice_universe.parquet")
    ice["date"] = pd.to_datetime(ice["date"]).astype("datetime64[ns]")
    ice["lockout_date"] = pd.to_datetime(ice["lockout_date"]).astype("datetime64[ns]")
    ice = ice.drop_duplicates(["cusip", "date"])
    ice["form_date"] = ice["date"]
    ice["date"] = (ice["date"] + pd.offsets.MonthEnd(1)).astype("datetime64[ns]")

    # ---- returns
    base = pd.read_parquet(IN + "base.parquet", columns=["cusip", "date", "ret_vw", "tret"])
    base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
    base = base[(base["date"] >= "2003-08-31") & (base["date"] <= "2020-09-30")]
    base = base.drop_duplicates(["cusip", "date"])
    base["r_exc"] = base["ret_vw"].astype("float64") - base["tret"].astype("float64")
    base = base[np.isfinite(base["r_exc"])][["cusip", "date", "r_exc"]]

    # ---- FISD
    fisd = pd.read_parquet(IN + "fisd_universe.parquet")
    fisd = fisd.drop_duplicates("cusip")
    fisd["offering_date"] = pd.to_datetime(fisd["offering_date"], errors="coerce").astype("datetime64[ns]")
    fisd["maturity"] = pd.to_datetime(fisd["maturity"], errors="coerce").astype("datetime64[ns]")

    df = base.merge(ch, on=["cusip", "date"], how="inner")
    df = df.merge(ice[["cusip", "date", "form_date", "lockout_date", "composite_rating",
                       "amount_outstanding", "in_default"]], on=["cusip", "date"], how="inner")
    df = df.merge(fisd[["cusip", "coupon_type", "offering_date", "maturity", "private_placement"]],
                  on="cusip", how="inner")

    # ---- complete cases
    df = df.dropna(subset=CHARS + ["r_exc"])

    # ---- index eligibility (formation-month information)
    obs = df["lockout_date"].fillna(df["form_date"])
    rating = df["composite_rating"]
    ig = rating <= 10
    size_ok = np.where(ig, df["amount_outstanding"] >= 250000, df["amount_outstanding"] >= 100000)
    mat_ok = df["maturity"] >= (df["form_date"] + pd.DateOffset(years=1))
    elig = (
        df["coupon_type"].isin(["F", "Z"])
        & (df["private_placement"] != "Y")
        & rating.between(1, 21)
        & (~df["in_default"].fillna(True).astype(bool))
        & size_ok
        & mat_ok
        & (df["offering_date"] <= obs)
    )
    df = df[elig.values]

    # ---- OAS / duration screens on unranked values
    eps = 1e-10
    df = df[(df["oas"] >= 0.005 - eps) & (df["oas"] <= 0.20 + eps) & (df["spread_dur"] >= 0.25 - eps)]

    # ---- scaling (DtS = spread duration x OAS in percentage points)
    dts = df["spread_dur"] * df["oas"] * 100.0
    df["scale_den"] = np.maximum(dts, 0.25)
    df["r_dts"] = df["r_exc"] / df["scale_den"]

    # ---- cross-sectional centred ranks per return month
    g = df.groupby("date")
    n = g["cusip"].transform("size").astype("float64")
    for c in CHARS:
        r = g[c].rank(method="average")
        df[c] = np.where(n > 1, (r - 1.0) / (n - 1.0).where(n > 1, 1.0) - 0.5, 0.0)

    out = df[["cusip", "date"] + CHARS + ["r_exc", "scale_den", "r_dts"]]
    out = out.sort_values(["date", "cusip"]).reset_index(drop=True)

    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/prepared_panel.parquet", index=False)


if __name__ == "__main__":
    main()
