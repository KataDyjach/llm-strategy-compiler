import numpy as np
import pandas as pd

IN = "/inputs/"
items = ["at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq", "cogs", "xt"]

# ---------- annual accounts ----------
main = pd.read_parquet(IN + "ccm_annual.parquet",
                       columns=["GVKEY", "datadate", "fyear"] + items)
main["curncd"] = "USD"
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                     columns=["GVKEY", "datadate", "fyear", "curncd"] + items)
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
main["src"] = 0
d1["src"] = 1
acc = pd.concat([main, d1], ignore_index=True)
acc["order"] = np.arange(len(acc))
acc["datadate"] = pd.to_datetime(acc["datadate"])
acc["prio"] = np.where(acc["cogs"].notna(), 0, np.where(acc["xt"].notna(), 1, 2))
acc = acc.sort_values(["GVKEY", "fyear", "prio", "datadate", "order"], kind="mergesort")
g = acc.groupby(["GVKEY", "fyear"], sort=False)
comb = g[items + ["curncd"]].first()
comb["datadate"] = g["datadate"].max()
comb = comb.reset_index()

# FX
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["exratm"].notna()].copy()
fx["pm"] = pd.to_datetime(fx["datadate"]).dt.to_period("M").astype("int64")
fxf = fx.groupby(["pm", "tocurm"], sort=False)["exratm"].first()
fxd = fxf.to_dict()


def get_fx(cur, dd):
    if cur is None or (isinstance(cur, float) and np.isnan(cur)) or pd.isna(cur):
        return np.nan
    if cur == "USD":
        return 1.0
    pm = dd.to_period("M").ordinal
    u = fxd.get((pm, "USD"))
    c = fxd.get((pm, cur))
    if u is None or c is None or c == 0:
        return np.nan
    return u / c


comb["fx"] = [get_fx(c, d) for c, d in zip(comb["curncd"], comb["datadate"])]

pref = comb["pstkrv"].fillna(comb["pstkl"]).fillna(comb["pstk"]).fillna(0.0)
be = comb["seq"].copy()
be = be.fillna(comb["ceq"] + pref)
be = be.fillna(comb["at"] - comb["lt"])
be = be.where(be > 0)
comb["be_usd"] = be * comb["fx"]
comb["avail"] = comb["datadate"].dt.to_period("M").astype("int64") + 6
comb = comb[["GVKEY", "fyear", "avail", "be_usd"]]
comb = comb.sort_values(["GVKEY", "avail", "fyear"])
comb = comb.drop_duplicates(["GVKEY", "avail"], keep="last")

# ---------- bond panel ----------
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["pm"] = eq["date"].dt.to_period("M").astype("int64")
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["pm"] = lk["date"].dt.to_period("M").astype("int64")
lk = lk[["cusip", "pm", "gvkey"]].drop_duplicates(["cusip", "pm"])
eq = eq.drop_duplicates(["cusip", "pm"])
df = eq.merge(lk, on=["cusip", "pm"], how="left")
df["gvkey"] = df["gvkey"].astype("float64")

has = df["gvkey"].notna()
left = df[has].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("pm")
comb = comb.sort_values("avail")
comb["GVKEY"] = comb["GVKEY"].astype("int64")
m = pd.merge_asof(left, comb, left_on="pm", right_on="avail",
                  left_by="gvkey", right_by="GVKEY", direction="backward")
ok = (m["pm"] - m["avail"]) <= 11
m["be_usd"] = m["be_usd"].where(ok)
mc = m["mcap"] / 1000.0
mc = mc.where(mc > 0)
m["value"] = m["be_usd"] / mc

out = df[["cusip", "date", "pm"]].merge(m[["cusip", "pm", "value"]], on=["cusip", "pm"], how="left")
out = out[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out["value"] = out["value"].replace([np.inf, -np.inf], np.nan)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
