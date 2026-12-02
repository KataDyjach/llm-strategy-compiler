import numpy as np
import pandas as pd

IN = "/inputs/"

def read(name, cols):
    return pd.read_parquet(IN + name, columns=cols)

def norm_cusip(s):
    return s.astype("string").str.strip().str.upper()

# ---------- annual accounts ----------
acols = ["GVKEY", "datadate", "at", "ceq", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
a_us = read("ccm_annual.parquet", acols)
a_ca = read("ccm_annual_d1.parquet", acols)

def prep(df):
    df = df.copy()
    df["datadate"] = pd.to_datetime(df["datadate"])
    df = df.groupby(["GVKEY", "datadate"], as_index=False).first()  # first non-null per item
    pref = df["pstkrv"].fillna(df["pstkl"]).fillna(df["pstk"])
    be = df["seq"]
    be = be.where(be.notna(), df["ceq"] + pref)
    be = be.where(be.notna(), df["at"] - df["lt"] - df["mib"].fillna(0.0))
    return pd.DataFrame({"gvkey": df["GVKEY"].astype("int64"),
                         "datadate": df["datadate"], "be": be})

us = prep(a_us)
ca = prep(a_ca)

# FX: USD per CAD
fx = read("fx_monthly.parquet", ["datadate", "tocurm", "exratm"])
fx["datadate"] = pd.to_datetime(fx["datadate"])
usd = fx[fx["tocurm"] == "USD"].groupby("datadate")["exratm"].last().rename("usd")
cad = fx[fx["tocurm"] == "CAD"].groupby("datadate")["exratm"].last().rename("cad")
rate = pd.concat([usd, cad], axis=1).sort_index()
rate["r"] = rate["usd"] / rate["cad"]
rate = rate["r"].dropna().reset_index().sort_values("datadate")
ca = ca.sort_values("datadate")
ca = pd.merge_asof(ca, rate, on="datadate", direction="backward")
ca["be"] = ca["be"] * ca["r"]
ca = ca[["gvkey", "datadate", "be"]]

acc = pd.concat([us, ca], ignore_index=True)
acc = acc.groupby(["gvkey", "datadate"], as_index=False).first()
acc["mi"] = acc["datadate"].dt.year * 12 + acc["datadate"].dt.month

# expand: usable months mi+6 .. mi+17; newest fiscal year wins
parts = []
for k in range(6, 18):
    p = acc[["gvkey", "datadate", "be", "mi"]].copy()
    p["t"] = p["mi"] + k
    parts.append(p)
exp = pd.concat(parts, ignore_index=True)
exp = exp.sort_values(["gvkey", "t", "datadate"]).drop_duplicates(["gvkey", "t"], keep="last")
exp = exp[["gvkey", "t", "be"]]

# ---------- bond panel ----------
lk = read("link.parquet", ["cusip", "date", "gvkey"])
lk["cusip"] = norm_cusip(lk["cusip"])
lk["t"] = lk["date"].dt.year * 12 + lk["date"].dt.month
lk = lk.drop_duplicates(["cusip", "t"])

eq = read("supplied_equity.parquet", ["cusip", "date", "mcap"])
eq["cusip"] = norm_cusip(eq["cusip"])
eq["t"] = eq["date"].dt.year * 12 + eq["date"].dt.month
eq["date"] = eq["date"] + pd.offsets.MonthEnd(0)
eq = eq.drop_duplicates(["cusip", "t"])

df = eq.merge(lk[["cusip", "t", "gvkey"]], on=["cusip", "t"], how="left")
df["gvkey"] = df["gvkey"].astype("Int64")
df = df.merge(exp.assign(gvkey=exp["gvkey"].astype("Int64")), on=["gvkey", "t"], how="left")

mcap_m = df["mcap"] / 1000.0
mcap_m = mcap_m.where(mcap_m > 0)
val = df["be"] / mcap_m
val = val.replace([np.inf, -np.inf], np.nan)

out = pd.DataFrame({"cusip": df["cusip"].astype(object),
                    "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
                    "value": val.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
