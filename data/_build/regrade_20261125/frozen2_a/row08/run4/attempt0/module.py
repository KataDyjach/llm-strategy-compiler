import numpy as np
import pandas as pd

IN = "/inputs/"

def mord(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")

# ---------------- bond panel ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["mo"] = mord(pd.to_datetime(link["date"]))
link = link.drop_duplicates(["cusip", "mo"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["mo"] = mord(pd.to_datetime(eq["date"]))
eq = eq.drop_duplicates(["cusip", "mo"])[["cusip", "mo", "mcap"]]

df = link.merge(eq, on=["cusip", "mo"], how="left")
df["gvkey"] = df["gvkey"].astype("Int64")
df["permno"] = df["permno"].astype("Int64")
df["permco"] = df["permco"].astype("Int64")

# company-level market cap (sum over distinct permnos in a permco)
has = df["permco"].notna() & df["permno"].notna() & df["mcap"].notna()
u = df.loc[has, ["permco", "permno", "mo", "mcap"]].drop_duplicates(["permco", "permno", "mo"])
comp = u.groupby(["permco", "mo"], as_index=False)["mcap"].sum().rename(columns={"mcap": "cmcap"})
df = df.merge(comp, on=["permco", "mo"], how="left")
df["mc"] = df["cmcap"].where(df["permco"].notna(), df["mcap"])
df["mc"] = df["mc"].where(df["mc"] > 0) / 1000.0  # millions USD

# ---------------- quarterly data ----------------
qc = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"]
q1 = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=qc)
q1["cur"] = "USD"
q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=qc + ["curncdq"])
q2["cur"] = q2["curncdq"].fillna("CAD")
q2 = q2.drop(columns="curncdq")
q = pd.concat([q1, q2], ignore_index=True)
q["datadate"] = pd.to_datetime(q["datadate"])
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")

fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["datadate"] = pd.to_datetime(fx["datadate"])
fxp = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
fac = (fxp["USD"] / fxp["CAD"]).rename("fac").reset_index()
q = q.merge(fac, on="datadate", how="left")
q["niq"] = np.where(q["cur"] == "USD", q["niq"], q["niq"] * q["fac"])
q = q.drop(columns=["fac", "cur"])

q = (q.sort_values(["GVKEY", "datadate"])
       .groupby(["GVKEY", "datadate"], as_index=False)
       .agg(fyearq=("fyearq", "first"), fqtr=("fqtr", "first"),
            rdq=("rdq", "min"), niq=("niq", "first")))
q["idx"] = q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64")
q = q.sort_values(["GVKEY", "idx", "datadate"]).drop_duplicates(["GVKEY", "idx"], keep="last")

base = q[["GVKEY", "idx", "niq"]]
ni4 = q["niq"].copy()
for k in (1, 2, 3):
    lag = base.copy()
    lag["idx"] = lag["idx"] + k
    lag = lag.rename(columns={"niq": "n%d" % k})
    q = q.merge(lag, on=["GVKEY", "idx"], how="left")
q["ni4"] = q[["niq", "n1", "n2", "n3"]].sum(axis=1, skipna=False)

dd_m = mord(q["datadate"])
rd_ok = q["rdq"].notna() & (q["rdq"] >= q["datadate"])
rd_m = (q["rdq"].dt.year * 12 + q["rdq"].dt.month - 1)
q["um"] = np.where(rd_ok, rd_m, dd_m + 4).astype("int64")

q = q.sort_values(["GVKEY", "um", "datadate"])
q["ddn"] = q["datadate"].astype("int64")
q["cm"] = q.groupby("GVKEY")["ddn"].cummax()
q = q[q["ddn"] == q["cm"]][["GVKEY", "um", "ni4"]].copy()
q = q.sort_values("um")

# ---------------- match ----------------
left = df.loc[df["gvkey"].notna(), ["gvkey", "mo"]].drop_duplicates()
left["GVKEY"] = left["gvkey"].astype("int64")
left = left[["GVKEY", "mo"]].sort_values("mo")
m = pd.merge_asof(left, q, left_on="mo", right_on="um", by="GVKEY", direction="backward")
m.loc[(m["mo"] - m["um"]) > 5, "ni4"] = np.nan
m = m[["GVKEY", "mo", "ni4"]]

df["GVKEY"] = df["gvkey"].astype("float64")
m["GVKEY"] = m["GVKEY"].astype("float64")
df = df.merge(m, on=["GVKEY", "mo"], how="left")

df["value"] = (df["ni4"] / df["mc"]).astype("float64")
df.loc[~np.isfinite(df["value"]), "value"] = np.nan
df.loc[df["gvkey"].isna(), "value"] = np.nan

df["date"] = (pd.to_datetime(dict(year=df["mo"] // 12, month=df["mo"] % 12 + 1, day=1))
              + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out.to_parquet("/output/result.parquet", index=False)
