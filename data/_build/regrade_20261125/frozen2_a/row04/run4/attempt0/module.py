import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond panel ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permco"])
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
for d in (link, eq):
    d["cusip"] = d["cusip"].astype(str).str.strip().str.upper()
    d["ym"] = (pd.to_datetime(d["date"]).dt.year * 12 + pd.to_datetime(d["date"]).dt.month - 1).astype("int64")
link = link.drop_duplicates(["cusip", "ym"])
eq = eq.drop_duplicates(["cusip", "ym"])

panel = eq[["cusip", "date", "ym", "mcap"]].merge(
    link[["cusip", "ym", "gvkey", "permco"]], on=["cusip", "ym"], how="left")
panel["date"] = (pd.to_datetime(panel["date"]) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")

# company-level market cap: one value per permco-month (no double counting)
panel.loc[~(panel["mcap"] > 0), "mcap"] = np.nan
pc = panel.dropna(subset=["permco"]).copy()
pc["permco"] = pc["permco"].astype("int64")
cm = pc.groupby(["permco", "ym"])["mcap"].max().rename("mcap_co").reset_index()
panel["permco"] = panel["permco"].astype("Int64")
panel = panel.merge(cm.assign(permco=cm["permco"].astype("Int64")), on=["permco", "ym"], how="left")
panel["mcap_use"] = panel["mcap_co"].where(panel["mcap_co"].notna(), panel["mcap"])
panel["mcap_musd"] = panel["mcap_use"] / 1000.0

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a1["cur"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
a2["cur"] = a2["curncd"].fillna("CAD")
a2 = a2.drop(columns="curncd")
a = pd.concat([a1, a2], ignore_index=True)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
a["pr"] = a["LINKPRIM"].map(prio).fillna(9)
a = a.sort_values(["GVKEY", "datadate", "pr"])
vals = ["at", "ceq", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq", "cur"]
a = a.groupby(["GVKEY", "datadate"], as_index=False)[vals].first()  # coalesce duplicates

# book equity incl. preferred
pref = a["pstk"].fillna(a["pstkrv"]).fillna(a["pstkl"])
be = a["seq"]
be = be.where(be.notna(), a["ceq"] + pref.fillna(0).where(a["ceq"].notna()))
be = be.where(be.notna(), a["at"] - a["lt"] - a["mib"].fillna(0))
a["be"] = be

# FX to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["ymk"] = fx["datadate"].str[:7]
fx = fx.drop_duplicates(["ymk", "tocurm"])
fxp = fx.pivot(index="ymk", columns="tocurm", values="exratm")
a["ymk"] = a["datadate"].str[:7]
rate = pd.Series(1.0, index=a.index)
nonusd = a["cur"] != "USD"
if nonusd.any():
    for c in a.loc[nonusd, "cur"].unique():
        m = a["cur"] == c
        if c in fxp.columns and "USD" in fxp.columns:
            r = (fxp["USD"] / fxp[c])
            rate[m] = a.loc[m, "ymk"].map(r).values
        else:
            rate[m] = np.nan
a["be_musd"] = a["be"] * rate

dt = pd.to_datetime(a["datadate"])
a["fym"] = (dt.dt.year * 12 + dt.dt.month - 1).astype("int64")
a["start"] = a["fym"] + 6
a["end"] = a["fym"] + 17
acc = a[["GVKEY", "start", "end", "be_musd"]].rename(columns={"GVKEY": "gvkey"})
acc["gvkey"] = acc["gvkey"].astype("int64")
acc = acc.sort_values("start")

# ---------- merge as-of ----------
has = panel["gvkey"].notna()
p1 = panel[has].copy()
p1["gvkey"] = p1["gvkey"].astype("int64")
p1 = p1.sort_values("ym")
m = pd.merge_asof(p1, acc, left_on="ym", right_on="start", by="gvkey", direction="backward")
m.loc[m["ym"] > m["end"], "be_musd"] = np.nan
m["value"] = m["be_musd"] / m["mcap_musd"]
m.loc[~np.isfinite(m["value"]), "value"] = np.nan

out = panel[["cusip", "date"]].copy()
out["value"] = np.nan
res = pd.concat([m[["cusip", "date", "value"]], out[~has.values]], ignore_index=True)
res["value"] = res["value"].astype("float64")
res["date"] = pd.to_datetime(res["date"]).astype("datetime64[ns]")
res = res.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
