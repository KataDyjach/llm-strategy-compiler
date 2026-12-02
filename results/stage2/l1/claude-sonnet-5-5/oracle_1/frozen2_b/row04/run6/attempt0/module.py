import pandas as pd
import numpy as np

IN = "/inputs/"
items = ["at", "ceq", "lt", "pstk", "pstkl", "pstkrv", "seq", "cogs", "xt"]

# ---------- annual accounts ----------
main = pd.read_parquet(IN + "ccm_annual.parquet",
                       columns=["GVKEY", "datadate", "fyear"] + items)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                     columns=["GVKEY", "datadate", "fyear", "curncd"] + items)
main["curncd"] = "USD"
d1["curncd"] = d1["curncd"].fillna("CAD")
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
main["order"] = np.arange(len(main))
d1["order"] = np.arange(len(d1))
acc = pd.concat([main, d1], ignore_index=True)
acc["fam"] = np.r_[np.zeros(len(main)), np.ones(len(d1))]
acc["prio"] = np.where(acc["cogs"].notna(), 0, np.where(acc["xt"].notna(), 1, 2))
acc = acc.sort_values(["GVKEY", "fyear", "prio", "datadate", "fam", "order"], kind="mergesort")
g = acc.groupby(["GVKEY", "fyear"], sort=False)
comb = g[items + ["curncd"]].first()
comb["datadate"] = g["datadate"].max()
comb = comb.reset_index()

pref = comb["pstkrv"].fillna(comb["pstkl"]).fillna(comb["pstk"]).fillna(0.0)
be = comb["seq"].copy()
be = be.fillna(comb["ceq"] + pref)
be = be.fillna(comb["at"] - comb["lt"])
be = be.where(be > 0)
comb["be"] = be

# ---------- FX ----------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["exratm"].notna()]
fx["ym"] = fx["datadate"].str[:7]
fx = fx.groupby(["ym", "tocurm"], sort=False)["exratm"].first().unstack()
usd = fx["USD"] if "USD" in fx.columns else None

def fx_rate(row_ym, cur):
    pass

comb["ym"] = comb["datadate"].str[:7]
rate = pd.Series(np.nan, index=comb.index)
is_usd = comb["curncd"] == "USD"
rate[is_usd] = 1.0
for c in comb.loc[~is_usd, "curncd"].dropna().unique():
    m = comb["curncd"] == c
    if c in fx.columns and usd is not None:
        r = (usd / fx[c])
        rate[m] = comb.loc[m, "ym"].map(r).values
comb["fx"] = rate
comb["bev"] = comb["be"] * comb["fx"]

# ---------- eligibility ----------
comb["fyend"] = pd.to_datetime(comb["datadate"]).dt.to_period("M")
comb["avail"] = comb["fyend"] + 6
rows = []
base = comb[["GVKEY", "fyear", "avail", "bev"]]
for k in range(12):
    t = base.copy()
    t["per"] = t["avail"] + k
    rows.append(t)
el = pd.concat(rows, ignore_index=True)
el = el.sort_values(["GVKEY", "per", "avail", "fyear"])
el = el.drop_duplicates(["GVKEY", "per"], keep="last")
el = el[["GVKEY", "per", "bev"]].rename(columns={"GVKEY": "gvkey"})

# ---------- bond panel ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["per"] = link["date"].dt.to_period("M")
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["per"] = eq["date"].dt.to_period("M")
eq = eq.drop_duplicates(["cusip", "per"])[["cusip", "per", "mcap"]]
link = link.drop_duplicates(["cusip", "per"])

p = link.merge(eq, on=["cusip", "per"], how="left")
p["gvkey"] = p["gvkey"].astype("Int64")
has = p["gvkey"].notna()
p["gv"] = p["gvkey"].astype("float64")
el["gv"] = el["gvkey"].astype("float64")
p = p.merge(el[["gv", "per", "bev"]], on=["gv", "per"], how="left")

mc = p["mcap"] / 1000.0
val = p["bev"] / mc.where(mc > 0)
val[~has] = np.nan
p["value"] = val.astype("float64")
p["date"] = p["per"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out = p[["cusip", "date", "value"]]
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
