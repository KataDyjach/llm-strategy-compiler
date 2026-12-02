import numpy as np
import pandas as pd

IN = "/inputs/"
items = ["at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq"]


def combine(df, extra=()):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    cols = items + list(extra)
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["datadate"] = g["_dd"].max()
    return out.reset_index()


# annual accounts
cols_main = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + items
main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols_main)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols_main + ["curncd"])
d1["curncd"] = d1["curncd"].fillna("CAD")
main = main[~main["GVKEY"].isin(d1["GVKEY"].unique())]
main["curncd"] = "USD"
m = combine(main, ["curncd"])
d = combine(d1, ["curncd"])
acc = pd.concat([m, d], ignore_index=True)

pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
be = acc["seq"].copy()
be = be.fillna(acc["ceq"] + pref)
be = be.fillna(acc["at"] - acc["lt"])
be = be.where(be > 0)
acc["be"] = be

# FX
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["exratm"].notna()].copy()
fx["ym"] = pd.to_datetime(fx["datadate"]).dt.to_period("M")
fx = fx.groupby(["ym", "tocurm"], sort=False)["exratm"].first().unstack()
acc["ym"] = acc["datadate"].dt.to_period("M")


def fxrate(row_ym, cur):
    pass


usd = fx["USD"] if "USD" in fx.columns else pd.Series(np.nan, index=fx.index)
fxv = np.full(len(acc), np.nan)
cur = acc["curncd"].values
ymv = acc["ym"]
for c in pd.unique(cur):
    idx = np.where(cur == c)[0]
    if c == "USD":
        fxv[idx] = 1.0
    elif c in fx.columns:
        r = usd / fx[c]
        fxv[idx] = r.reindex(ymv.iloc[idx]).values
acc["fx"] = fxv
acc["beusd"] = acc["be"] * acc["fx"]

# availability windows
acc["avail"] = acc["ym"] + 6
acc = acc[["GVKEY", "fyear", "avail", "beusd"]]
parts = []
for k in range(12):
    t = acc.copy()
    t["ym"] = t["avail"] + k
    parts.append(t)
exp = pd.concat(parts, ignore_index=True)
exp["av"] = exp["avail"].astype("int64") if False else exp["avail"].map(lambda p: p.ordinal) if False else exp["avail"].apply(lambda p: p.ordinal)
exp = exp.sort_values(["GVKEY", "ym", "av", "fyear"])
exp = exp.drop_duplicates(["GVKEY", "ym"], keep="last")[["GVKEY", "ym", "beusd"]]

# bonds
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["ym"] = eq["date"].dt.to_period("M")
eq = eq.drop_duplicates(["cusip", "ym"])
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["ym"] = lk["date"].dt.to_period("M")
lk = lk.drop_duplicates(["cusip", "ym"])[["cusip", "ym", "gvkey"]]
df = eq.merge(lk, on=["cusip", "ym"], how="left")
df["GVKEY"] = df["gvkey"].astype("Int64")
exp["GVKEY"] = exp["GVKEY"].astype("Int64")
df = df.merge(exp, on=["GVKEY", "ym"], how="left")
mc = df["mcap"].where(df["mcap"] > 0) / 1000.0
val = df["beusd"] / mc
val = val.replace([np.inf, -np.inf], np.nan)
out = pd.DataFrame({"cusip": df["cusip"].astype(str),
                    "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
                    "value": val.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
