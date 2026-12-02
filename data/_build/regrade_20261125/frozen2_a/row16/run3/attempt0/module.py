import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond-month keys ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["mt"] = link["date"].dt.year * 12 + (link["date"].dt.month - 1)
link = link.drop_duplicates(["cusip", "mt"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["mt"] = eq["date"].dt.year * 12 + (eq["date"].dt.month - 1)
eq = eq.drop_duplicates(["cusip", "mt"])[["cusip", "mt", "mcap"]]

df = link.merge(eq, on=["cusip", "mt"], how="left")
df.loc[~(df["mcap"] > 0), "mcap"] = np.nan
df["gvkey"] = df["gvkey"].astype("Int64")
df["permco"] = df["permco"].astype("Int64")
df["permno"] = df["permno"].astype("Int64")

# company-level equity value: sum over distinct permnos within permco
has_co = df["permco"].notna() & df["permno"].notna()
sub = df.loc[has_co & df["mcap"].notna(), ["permco", "permno", "mt", "mcap"]]
sub = sub.drop_duplicates(["permco", "permno", "mt"])
co = sub.groupby(["permco", "mt"], as_index=False)["mcap"].sum().rename(columns={"mcap": "co_me"})
df = df.merge(co, on=["permco", "mt"], how="left")
df["me"] = np.where(has_co, df["co_me"], df["mcap"])
df["me"] = df["me"] / 1000.0  # thousands -> millions
df.loc[~(df["me"] > 0), "me"] = np.nan

# ---------- annual accounts ----------
items = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]
cols = ["GVKEY", "LINKPRIM", "datadate"] + items
a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a["cur"] = "USD"
d = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
d["cur"] = d["curncd"].fillna("CAD")
d = d.drop(columns=["curncd"])

fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx.groupby(["datadate", "tocurm"], as_index=False)["exratm"].mean()
fxp = fx.pivot(index="datadate", columns="tocurm", values="exratm").sort_index().ffill()
fxp.index = pd.to_datetime(fxp.index)

d["datadate"] = pd.to_datetime(d["datadate"])
if "USD" in fxp.columns and "CAD" in fxp.columns:
    usd_per_cad = (fxp["USD"] / fxp["CAD"]).rename("fxr")
    d = d.sort_values("datadate")
    r = usd_per_cad.reset_index().rename(columns={"datadate": "fxdate"}).sort_values("fxdate")
    d = pd.merge_asof(d, r, left_on="datadate", right_on="fxdate", direction="backward")
else:
    d["fxr"] = np.nan
for c in items:
    d[c] = d[c] * d["fxr"]
d = d.drop(columns=["fxr", "fxdate"], errors="ignore")

a["datadate"] = pd.to_datetime(a["datadate"])
acc = pd.concat([a, d], ignore_index=True)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["pr"] = acc["LINKPRIM"].map(prio).fillna(4)
acc = acc.sort_values(["GVKEY", "datadate", "pr"])
acc = acc.groupby(["GVKEY", "datadate"], as_index=False)[items].first()

pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
debt = acc["dlc"].fillna(0.0) + acc["dltt"].fillna(0.0)
debt = debt.where(acc["dlc"].notna() | acc["dltt"].notna())
acc["nonequity"] = debt + acc["mib"].fillna(0.0) + pref - acc["che"] - acc["invt"].fillna(0.0)
acc["m0"] = acc["datadate"].dt.year * 12 + (acc["datadate"].dt.month - 1) + 6
acc = acc[["GVKEY", "datadate", "m0", "nonequity"]].dropna(subset=["m0"])
acc = acc.sort_values(["m0", "datadate"])
acc["GVKEY"] = acc["GVKEY"].astype("int64")

# ---------- as-of match ----------
left = df[df["gvkey"].notna()][["cusip", "mt", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("mt")
# one record per (gvkey, m0): latest datadate (sorted ascending, keep last)
acc1 = acc.drop_duplicates(["GVKEY", "m0"], keep="last")
m = pd.merge_asof(left, acc1.rename(columns={"GVKEY": "gvkey"}),
                  left_on="mt", right_on="m0", by="gvkey", direction="backward")
m.loc[m["mt"] > m["m0"] + 11, "nonequity"] = np.nan
m = m[["cusip", "mt", "nonequity"]]

df = df.merge(m, on=["cusip", "mt"], how="left")
df["value"] = (df["me"] + df["nonequity"]) / df["me"]
df["value"] = df["value"].replace([np.inf, -np.inf], np.nan).astype("float64")

# month end date
per = pd.PeriodIndex.from_fields(year=df["mt"] // 12, month=df["mt"] % 12 + 1, freq="M")
df["date"] = per.to_timestamp(how="end").normalize().astype("datetime64[ns]")

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
