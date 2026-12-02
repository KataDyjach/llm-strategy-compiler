import pandas as pd
import numpy as np
import os

IN = "/inputs/"

def mnum(s):
    d = pd.to_datetime(s, errors="coerce")
    return (d.dt.year * 12 + d.dt.month - 1)

# ---------- keys ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp("M").dt.normalize()
link["gvkey"] = link["gvkey"].astype("Int64")
link = link.drop_duplicates(["cusip", "date"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["date"] = pd.to_datetime(eq["date"]).dt.to_period("M").dt.to_timestamp("M").dt.normalize()
eq = eq.drop_duplicates(["cusip", "date"])

# ---------- quarterly ----------
q1 = pd.read_parquet(IN + "ccm_quarterly.parquet",
                     columns=["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"])
q1["cur"] = "USD"
q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                     columns=["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"])
q2["cur"] = "CAD"
q = pd.concat([q1, q2], ignore_index=True)
q = q.rename(columns={"GVKEY": "gvkey"})
q["dd"] = pd.to_datetime(q["datadate"], errors="coerce")
q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q.dropna(subset=["dd"])
q = q.groupby(["gvkey", "dd"], as_index=False).agg(
    fyearq=("fyearq", "first"), fqtr=("fqtr", "first"),
    rd=("rd", "min"), niq=("niq", "first"), cur=("cur", "first"))

# FX conversion to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
fxp["cad_usd"] = fxp["USD"] / fxp["CAD"]
fxp = fxp[["cad_usd"]].reset_index()
fxp["dd"] = pd.to_datetime(fxp["datadate"])
fxp["ym"] = fxp["dd"].dt.year * 12 + fxp["dd"].dt.month
fxm = fxp.drop_duplicates("ym").set_index("ym")["cad_usd"]
q["ym"] = q["dd"].dt.year * 12 + q["dd"].dt.month
rate = np.where(q["cur"] == "CAD", q["ym"].map(fxm), 1.0)
q["ni"] = q["niq"] * rate  # USD millions

# four-quarter sum by fiscal position
q = q.dropna(subset=["fyearq", "fqtr"])
q["pos"] = q["fyearq"].astype(int) * 4 + q["fqtr"].astype(int)
q = q.sort_values(["gvkey", "pos", "dd"]).drop_duplicates(["gvkey", "pos"], keep="last")
base = q[["gvkey", "pos", "ni"]]
tot = q[["gvkey", "pos", "dd", "rd", "ni"]].copy()
tot = tot.rename(columns={"ni": "ni0"})
for k in (1, 2, 3):
    sh = base.copy()
    sh["pos"] = sh["pos"] + k
    sh = sh.rename(columns={"ni": "ni%d" % k})
    tot = tot.merge(sh, on=["gvkey", "pos"], how="left")
tot["ttm"] = tot[["ni0", "ni1", "ni2", "ni3"]].sum(axis=1, skipna=False)

# usable month
ddm = tot["dd"].dt.year * 12 + tot["dd"].dt.month - 1
rdm = tot["rd"].dt.year * 12 + tot["rd"].dt.month - 1
ok = tot["rd"].notna() & (tot["rd"] >= tot["dd"])
tot["um"] = np.where(ok, rdm, ddm + 4)
tot["um"] = tot["um"].astype(int)

# drop older quarters that become usable after a newer one
tot = tot.sort_values(["gvkey", "um", "dd"])
tot["cm"] = tot.groupby("gvkey")["dd"].cummax()
tot = tot[tot["dd"] == tot["cm"]]

parts = []
for k in range(6):
    p = tot[["gvkey", "um", "dd", "ttm"]].copy()
    p["m"] = p["um"] + k
    parts.append(p)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["gvkey", "m", "dd"]).drop_duplicates(["gvkey", "m"], keep="last")
ex = ex[["gvkey", "m", "ttm"]]

# ---------- combine ----------
df = eq.merge(link, on=["cusip", "date"], how="left")
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df["gvkey"] = df["gvkey"].astype("float64")
ex["gvkey"] = ex["gvkey"].astype("float64")
df = df.merge(ex, on=["gvkey", "m"], how="left")
mc = df["mcap"].where(df["mcap"] > 0)
df["value"] = (df["ttm"] * 1000.0 / mc).astype("float64")
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
