import numpy as np
import pandas as pd

IN = "/inputs/"
items = ["che", "cogs", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv", "xt"]


def midx(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


def combine(df, has_cur):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    cols = items + (["curncd"] if has_cur else [])
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["_dd"] = g["_dd"].max()
    out = out.reset_index()
    if not has_cur:
        out["curncd"] = "USD"
    else:
        out["curncd"] = out["curncd"].fillna("CAD")
    return out


main = pd.read_parquet(IN + "ccm_annual.parquet", columns=["GVKEY", "datadate", "fyear"] + items)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=["GVKEY", "datadate", "fyear", "curncd"] + items)
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
acc = pd.concat([combine(main, False), combine(d1, True)], ignore_index=True)

acc["_dd"] = pd.to_datetime(acc["_dd"])
acc["ym"] = (acc["_dd"].dt.year * 12 + acc["_dd"].dt.month - 1).astype("int64")
acc["avail"] = acc["ym"] + 6

# FX
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["exratm"].notna()].copy()
fx["ym"] = midx(fx["datadate"])
fx = fx.groupby(["ym", "tocurm"], sort=False)["exratm"].first().unstack()
usd = fx["USD"] if "USD" in fx.columns else pd.Series(np.nan, index=fx.index)


def fxrate(cur, ym):
    if cur == "USD":
        return 1.0
    if cur not in fx.columns:
        return np.nan
    return (usd / fx[cur]).get(ym, np.nan)


fxmap = {}
for c in acc["curncd"].unique():
    if c == "USD":
        continue
    fxmap[c] = (usd / fx[c]) if c in fx.columns else pd.Series(dtype=float)
rate = np.ones(len(acc))
nonusd = (acc["curncd"] != "USD").values
r = np.full(len(acc), np.nan)
for c, s in fxmap.items():
    m = (acc["curncd"] == c).values
    r[m] = acc.loc[m, "ym"].map(s).values
rate = np.where(nonusd, r, 1.0)
acc["fx"] = rate

# adjustment amount (reporting currency millions)
debt = acc[["dlc", "dltt"]].sum(axis=1, min_count=1)
pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
adj = debt + acc["mib"].fillna(0.0) + pref - acc["che"] - acc["invt"].fillna(0.0)
acc["adj_usd"] = adj * acc["fx"]

# expand to 12 usable months
rows = []
base = acc[["GVKEY", "fyear", "avail", "adj_usd"]]
for k in range(12):
    t = base.copy()
    t["m"] = t["avail"] + k
    rows.append(t)
exp = pd.concat(rows, ignore_index=True)
exp = exp.sort_values(["GVKEY", "m", "avail", "fyear"], ascending=[True, True, False, False])
exp = exp.drop_duplicates(["GVKEY", "m"], keep="first")[["GVKEY", "m", "adj_usd"]]
exp = exp.rename(columns={"GVKEY": "gvkey"})

# bond panel
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["m"] = (eq["date"].dt.year * 12 + eq["date"].dt.month - 1).astype("int64")
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["m"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")
lk = lk[["cusip", "m", "gvkey"]].drop_duplicates(["cusip", "m"])

p = eq.merge(lk, on=["cusip", "m"], how="left")
p["gvkey"] = p["gvkey"].astype("Int64")
p = p.merge(exp.astype({"gvkey": "int64"}), on=["gvkey", "m"], how="left") if False else p
p["gvkey_i"] = p["gvkey"].astype("float64")
exp["gvkey_i"] = exp["gvkey"].astype("float64")
p = p.merge(exp[["gvkey_i", "m", "adj_usd"]], on=["gvkey_i", "m"], how="left")

E = p["mcap"] / 1000.0
E = E.where(E > 0)
val = (E + p["adj_usd"]) / E
val = val.replace([np.inf, -np.inf], np.nan)

out = pd.DataFrame({"cusip": p["cusip"].astype(str), "date": p["date"], "value": val.astype("float64")})
out = out.drop_duplicates(["cusip", "date"], keep="first")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
