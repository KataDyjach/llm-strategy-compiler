import numpy as np
import pandas as pd
import os

IN = "/inputs/"


def mon_idx(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


# ---------------- quarterly data ----------------
qm = pd.read_parquet(IN + "ccm_quarterly.parquet",
                     columns=["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"])
qm["cur"] = "USD"
qd = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                     columns=["GVKEY", "datadate", "fyearq", "fqtr", "curncdq", "rdq", "niq"])
qd["cur"] = qd["curncdq"].fillna("CAD")
qd = qd.drop(columns=["curncdq"])
# main (USD) rows take precedence over the CAD file for the same firm-quarter
q = pd.concat([qm, qd], ignore_index=True)
q["GVKEY"] = q["GVKEY"].astype("int64")
q["dd"] = pd.to_datetime(q["datadate"])
q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
q.loc[q["rd"] < q["dd"], "rd"] = pd.NaT   # report date before quarter end is invalid
q["src"] = (q["cur"] != "USD").astype(int)
q = q.sort_values(["GVKEY", "dd", "src"])
g = q.groupby(["GVKEY", "dd", "src"], as_index=False).agg(
    fyearq=("fyearq", "first"), fqtr=("fqtr", "first"), rd=("rd", "min"),
    niq=("niq", "first"), cur=("cur", "first"))
g = g.sort_values(["GVKEY", "dd", "src"]).drop_duplicates(["GVKEY", "dd"], keep="first")

# currency conversion to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
fxp["f"] = fxp["USD"] / fxp["CAD"]
g["ds"] = g["dd"].dt.strftime("%Y-%m-%d")
g["fxf"] = np.where(g["cur"] == "USD", 1.0, g["ds"].map(fxp["f"]))
g["niq"] = g["niq"] * g["fxf"]

g["mi"] = mon_idx(g["dd"])
g["idx"] = (g["fyearq"] * 4 + g["fqtr"]).astype("int64")
g = g.sort_values(["GVKEY", "idx", "dd"]).drop_duplicates(["GVKEY", "idx"], keep="last")

# usable month
rdm = mon_idx(g["rd"].fillna(pd.Timestamp("1900-01-01")))
g["m0"] = np.where(g["rd"].notna(), rdm, g["mi"] + 4)

# trailing four-quarter sum (all four needed)
base = g[["GVKEY", "idx", "niq"]]
ttm = g["niq"].copy()
for k in (1, 2, 3):
    sh = base.copy()
    sh["idx"] = sh["idx"] + k
    sh = sh.rename(columns={"niq": "n%d" % k})
    g = g.merge(sh, on=["GVKEY", "idx"], how="left")
    ttm = None
g["ttm"] = g[["niq", "n1", "n2", "n3"]].sum(axis=1, skipna=False)

# newest quarter (by quarter end) that has become usable
qq = g[["GVKEY", "mi", "m0", "ttm"]].sort_values(["GVKEY", "m0", "mi"]).reset_index(drop=True)
qq["cmi"] = qq.groupby("GVKEY")["mi"].cummax()
asof_right = qq[["GVKEY", "m0", "cmi"]].sort_values(["m0", "GVKEY"]).reset_index(drop=True)
lookup = g[["GVKEY", "mi", "m0", "ttm"]].rename(columns={"mi": "cmi", "m0": "qm0"})

# ---------------- bond panel ----------------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["month"] = mon_idx(lk["date"])
lk = lk.drop_duplicates(["cusip", "month"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["month"] = mon_idx(eq["date"])
eq = eq.drop_duplicates(["cusip", "month"])

df = eq.merge(lk[["cusip", "month", "gvkey"]], on=["cusip", "month"], how="left")
df["gvkey"] = df["gvkey"].astype("Int64")

obs = df.loc[df["gvkey"].notna(), ["gvkey", "month"]].drop_duplicates()
obs["GVKEY"] = obs["gvkey"].astype("int64")
obs = obs[["GVKEY", "month"]].sort_values(["month", "GVKEY"]).reset_index(drop=True)
obs = pd.merge_asof(obs, asof_right, left_on="month", right_on="m0", by="GVKEY",
                    direction="backward")
obs = obs.merge(lookup, on=["GVKEY", "cmi"], how="left")
ok = obs["cmi"].notna() & (obs["month"] >= obs["qm0"]) & (obs["month"] <= obs["qm0"] + 5)
obs["ttm_ok"] = np.where(ok, obs["ttm"], np.nan)
obs = obs[["GVKEY", "month", "ttm_ok"]]

df["GVKEY"] = df["gvkey"].astype("float64")
obs["GVKEY"] = obs["GVKEY"].astype("float64")
df = df.merge(obs, on=["GVKEY", "month"], how="left")

mcap = df["mcap"].where(df["mcap"] > 0)
df["value"] = (df["ttm_ok"] * 1000.0 / mcap).astype("float64")   # niq in $mm, mcap in $000
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
    "value": df["value"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
