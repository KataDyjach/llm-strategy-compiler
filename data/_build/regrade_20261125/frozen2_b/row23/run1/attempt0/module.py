import numpy as np
import pandas as pd

IN = "/inputs/"


def mi_from_dt(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("float64")


def norm_cusip(s):
    return s.astype("string").str.strip().str.upper()


def to_dt(s):
    return pd.to_datetime(s, errors="coerce")


# ---------------- FX ----------------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["mi"] = mi_from_dt(to_dt(fx["datadate"]))
fx = fx.dropna(subset=["mi"])
fx["tocurm"] = fx["tocurm"].astype("string").str.strip().str.upper()
fxg = fx.groupby(["mi", "tocurm"])["exratm"].first()  # first observed per month/currency
fxd = fxg.to_dict()


def fx_usd_per(cur, mi):
    """vectorised: cur array of str, mi array of float month idx"""
    out = np.full(len(mi), np.nan)
    cur = np.asarray(cur, dtype=object)
    mi = np.asarray(mi, dtype="float64")
    for i in range(len(mi)):
        pass
    return out


def fx_table(cur_series, mi_series):
    df = pd.DataFrame({"cur": cur_series.astype("string").str.strip().str.upper().fillna("USD").values,
                       "mi": mi_series.values})
    u = df.drop_duplicates().copy()
    vals = []
    for c, m in zip(u["cur"], u["mi"]):
        if c == "USD":
            vals.append(1.0)
        elif np.isnan(m):
            vals.append(np.nan)
        else:
            a = fxd.get((m, "USD"), np.nan)
            b = fxd.get((m, c), np.nan)
            if np.isnan(a) or np.isnan(b) or b == 0:
                vals.append(np.nan)
            else:
                vals.append(a / b)
    u["fx"] = vals
    r = df.merge(u, on=["cur", "mi"], how="left")
    return r["fx"].values


# ---------------- Annual ----------------
acols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
a_main = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
a_d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols + ["curncd"])
d1_a_keys = set(a_d1["GVKEY"].unique())
a_main = a_main[~a_main["GVKEY"].isin(d1_a_keys)].copy()
a_main["curncd"] = "USD"
a_d1["curncd"] = a_d1["curncd"].fillna("CAD")
a_main["_ord"] = np.arange(len(a_main))
a_d1["_ord"] = np.arange(len(a_d1)) + len(a_main)
ann = pd.concat([a_main, a_d1], ignore_index=True)
ann["datadate"] = to_dt(ann["datadate"])
ann = ann.dropna(subset=["datadate", "fyear"])
ann["prio"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["prio", "datadate", "_ord"], kind="mergesort")
g = ann.groupby(["GVKEY", "fyear"], sort=False)
A = g[["dlc", "dltt", "curncd"]].first()
A["datadate"] = g["datadate"].max()
A = A.reset_index()
A["dmi"] = mi_from_dt(A["datadate"])
A["avail"] = A["dmi"] + 6
A["fx"] = fx_table(A["curncd"], A["dmi"])
A = A.sort_values(["GVKEY", "avail", "fyear"], kind="mergesort")
A = A.drop_duplicates(["GVKEY", "avail"], keep="last")
A = A[["GVKEY", "avail", "dlc", "dltt", "fx"]].rename(
    columns={"GVKEY": "gvkey", "dlc": "a_dlc", "dltt": "a_dltt", "fx": "a_fx"})
A["gvkey"] = A["gvkey"].astype("int64")
A["avail"] = A["avail"].astype("int64")

# ---------------- Quarterly ----------------
qcols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlttq"]
q_main = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=qcols + ["dlcq"])
q_d1 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=qcols + ["curncdq"])
d1_q_keys = set(q_d1["GVKEY"].unique())
q_main = q_main[~q_main["GVKEY"].isin(d1_q_keys)].copy()
q_main["curncdq"] = "USD"
q_d1["curncdq"] = q_d1["curncdq"].fillna("CAD")
q_d1["dlcq"] = np.nan
q_main["_ord"] = np.arange(len(q_main))
q_d1["_ord"] = np.arange(len(q_d1)) + len(q_main)
qq = pd.concat([q_main, q_d1[q_main.columns]], ignore_index=True)
qq["datadate"] = to_dt(qq["datadate"])
qq["rdq"] = to_dt(qq["rdq"])
qq = qq.dropna(subset=["datadate", "fyearq", "fqtr"])
qq["prio"] = np.where(qq["cogsq"].notna(), 0, 1)
qq = qq.sort_values(["prio", "_ord"], kind="mergesort")
g = qq.groupby(["GVKEY", "datadate"], sort=False)
Q = g[["fyearq", "fqtr", "rdq", "dlcq", "dlttq", "curncdq"]].first().reset_index()
Q["dmi"] = mi_from_dt(Q["datadate"])
ok = Q["rdq"].notna() & (Q["rdq"] >= Q["datadate"])
Q["avail"] = np.where(ok, mi_from_dt(Q["rdq"]), Q["dmi"] + 4)
Q["fx"] = fx_table(Q["curncdq"], Q["dmi"])
Q["key"] = ((4 * Q["fyearq"] + Q["fqtr"]).astype("int64") * 100000
            + (Q["datadate"].astype("datetime64[ns]").astype("int64") // 86400 // 10**9)).astype("int64")
Q["GVKEY"] = Q["GVKEY"].astype("int64")
Q["avail"] = Q["avail"].astype("int64")
Q = Q.sort_values(["GVKEY", "avail", "key"], kind="mergesort").reset_index(drop=True)
Q["best"] = Q.groupby("GVKEY")["key"].cummax()
E = Q.drop_duplicates(["GVKEY", "avail"], keep="last")[["GVKEY", "avail", "best"]]
E = E.rename(columns={"GVKEY": "gvkey"})
Qrec = Q[["GVKEY", "key", "avail", "dlcq", "dlttq", "fx"]].rename(
    columns={"GVKEY": "gvkey", "avail": "q_avail", "fx": "q_fx"})
Qrec = Qrec.drop_duplicates(["gvkey", "key"])

# ---------------- Panel ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = norm_cusip(link["cusip"])
link["mi"] = mi_from_dt(pd.to_datetime(link["date"])).astype("int64")
link = link.drop_duplicates(["cusip", "mi"], keep="first").reset_index(drop=True)

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap", "sd_E", "mu_E"])
eq["cusip"] = norm_cusip(eq["cusip"])
eq["mi"] = mi_from_dt(pd.to_datetime(eq["date"])).astype("int64")
eq = eq.drop(columns=["date"]).drop_duplicates(["cusip", "mi"], keep="first")

panel = link.merge(eq, on=["cusip", "mi"], how="left")

# unique (gvkey, month) pairs
pr = panel.loc[panel["gvkey"].notna(), ["gvkey", "mi"]].drop_duplicates().copy()
pr["gvkey"] = pr["gvkey"].astype("int64")
pr = pr.rename(columns={"mi": "t"}).sort_values("t").reset_index(drop=True)

# annual asof
As = A.sort_values("avail")
pr = pd.merge_asof(pr, As, left_on="t", right_on="avail", by="gvkey", direction="backward")
expired = pr["avail"].isna() | (pr["t"] >= pr["avail"] + 12)
for c in ["a_dlc", "a_dltt", "a_fx"]:
    pr.loc[expired, c] = np.nan
pr = pr.drop(columns=["avail"])

# quarterly asof
pr = pr.sort_values("t").reset_index(drop=True)
pr = pd.merge_asof(pr, E.sort_values("avail"), left_on="t", right_on="avail", by="gvkey", direction="backward")
pr = pr.drop(columns=["avail"])
pr = pr.merge(Qrec, left_on=["gvkey", "best"], right_on=["gvkey", "key"], how="left")
qexp = pr["q_avail"].isna() | (pr["t"] >= pr["q_avail"] + 6)
for c in ["dlcq", "dlttq", "q_fx"]:
    pr.loc[qexp, c] = np.nan

# default point
dlcq_eff = pr["dlcq"].where(~(pr["dlcq"].isna() & pr["dlttq"].notna()), pr["a_dlc"])
dlcq_eff = np.where(pr["dlcq"].isna() & pr["dlttq"].notna(), pr["a_dlc"], pr["dlcq"])
dlcq_eff = pd.Series(dlcq_eff, index=pr.index)
anyq = dlcq_eff.notna() | pr["dlttq"].notna()
dpq = (dlcq_eff.fillna(0) + 0.5 * pr["dlttq"].fillna(0)).where(anyq) * pr["q_fx"]
anya = pr["a_dlc"].notna() | pr["a_dltt"].notna()
dpa = (pr["a_dlc"].fillna(0) + 0.5 * pr["a_dltt"].fillna(0)).where(anya) * pr["a_fx"]
dp = dpq.where(dpq > 0, dpa)
dp = dp.where(dp > 0)
pr["dp"] = dp
pr = pr[["gvkey", "t", "dp"]].rename(columns={"t": "mi"})

panel["gvkey"] = panel["gvkey"].astype("Int64")
pr["gvkey"] = pr["gvkey"].astype("Int64")
panel = panel.merge(pr, on=["gvkey", "mi"], how="left")

Ev = panel["mcap"] / 1000.0
Ev = Ev.where(Ev > 0)
sE = panel["sd_E"]
mu = panel["mu_E"]
D = panel["dp"]
sD = 0.05 + 0.25 * sE
sA = (Ev * sE + D * sD) / (Ev + D)
with np.errstate(all="ignore"):
    dd = (np.log((Ev + D) / D) + mu - sA ** 2 / 2) / sA
dd = dd.where(np.isfinite(dd) & (sA > 0))

yrs = (panel["mi"] // 12).astype("int64")
mons = (panel["mi"] % 12 + 1).astype("int64")
dt = pd.to_datetime(pd.DataFrame({"year": yrs, "month": mons, "day": 1})) + pd.offsets.MonthEnd(0)
out = pd.DataFrame({"cusip": panel["cusip"].astype(str),
                    "date": dt.astype("datetime64[ns]"),
                    "value": dd.astype("float64")})
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
