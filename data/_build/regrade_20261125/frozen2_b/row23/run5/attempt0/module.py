import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(s):
    s = pd.to_datetime(s, errors="coerce")
    return (s.dt.year * 12 + s.dt.month - 1)


# ---------------- FX ----------------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["exratm"].notna()].copy()
fx["m"] = midx(fx["datadate"])
fx = fx.dropna(subset=["m"])
fx["m"] = fx["m"].astype("int64")
fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first()
fxd = fx.to_dict()


def fx_usd(curr, m):
    out = np.full(len(m), np.nan)
    for i, (c, mm) in enumerate(zip(curr, m)):
        if c == "USD":
            out[i] = 1.0
        elif pd.isna(mm):
            continue
        else:
            u = fxd.get((int(mm), "USD"))
            o = fxd.get((int(mm), c))
            if u is not None and o is not None and o != 0:
                out[i] = u / o
    return out


# ---------------- Annual ----------------
def prep_annual(path, d1):
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
    if d1:
        cols.append("curncd")
    a = pd.read_parquet(IN + path, columns=cols)
    a["order"] = np.arange(len(a))
    a["datadate"] = pd.to_datetime(a["datadate"], errors="coerce")
    a = a.dropna(subset=["datadate"])
    a["pr"] = np.where(a["cogs"].notna(), 0, np.where(a["xt"].notna(), 1, 2))
    a = a.sort_values(["GVKEY", "fyear", "pr", "datadate", "order"], kind="mergesort")
    g = a.groupby(["GVKEY", "fyear"], sort=False)
    r = g[["dlc", "dltt"]].first()
    r["datadate"] = g["datadate"].max()
    r = r.reset_index()
    r["curr"] = "CAD" if d1 else "USD"
    return r


am = prep_annual("ccm_annual.parquet", False)
ad = prep_annual("ccm_annual_d1.parquet", True)
am = am[~am["GVKEY"].isin(set(ad["GVKEY"]))]
A = pd.concat([am, ad], ignore_index=True)
A["dm"] = midx(A["datadate"]).astype("int64")
A["avail"] = A["dm"] + 6
A["fx"] = fx_usd(A["curr"].values, A["dm"].values)
A["key"] = A["avail"] * 10000 + A["fyear"]
A = A.sort_values(["key"]).reset_index(drop=True)
A = A[["GVKEY", "key", "avail", "dlc", "dltt", "fx"]]
A.columns = ["gvkey", "key", "a_avail", "a_dlc", "a_dltt", "a_fx"]

# ---------------- Quarterly ----------------
def prep_q(path, d1):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlttq"]
    if not d1:
        cols.append("dlcq")
    if d1:
        cols.append("curncdq")
    q = pd.read_parquet(IN + path, columns=cols)
    if d1:
        q["dlcq"] = np.nan
    q["order"] = np.arange(len(q))
    q["datadate"] = pd.to_datetime(q["datadate"], errors="coerce")
    q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
    q = q.dropna(subset=["datadate", "fyearq", "fqtr"])
    q["pr"] = np.where(q["cogsq"].notna(), 0, 1)
    q = q.sort_values(["GVKEY", "datadate", "pr", "order"], kind="mergesort")
    g = q.groupby(["GVKEY", "datadate"], sort=False)
    r = g[["dlcq", "dlttq", "rdq"]].first()
    r["fyearq"] = g["fyearq"].first()
    r["fqtr"] = g["fqtr"].first()
    r = r.reset_index()
    r["curr"] = "CAD" if d1 else "USD"
    return r


qm = prep_q("ccm_quarterly.parquet", False)
qd = prep_q("ccm_quarterly_d1.parquet", True)
qm = qm[~qm["GVKEY"].isin(set(qd["GVKEY"]))]
Q = pd.concat([qm, qd], ignore_index=True)
Q["dm"] = midx(Q["datadate"]).astype("int64")
use_rdq = Q["rdq"].notna() & (Q["rdq"] >= Q["datadate"])
Q["avail"] = np.where(use_rdq, midx(Q["rdq"]).fillna(0).astype("int64"), Q["dm"] + 4)
Q["fx"] = fx_usd(Q["curr"].values, Q["dm"].values)
Q["qkey"] = (4 * Q["fyearq"] + Q["fqtr"]).astype("int64") * 1000000 + (
    Q["datadate"].astype("int64") // 86400 // 10**9
).astype("int64") if False else (4 * Q["fyearq"] + Q["fqtr"]).astype("int64") * 1000000 + (
    (Q["datadate"] - pd.Timestamp("1900-01-01")).dt.days.astype("int64")
)
Q = Q.sort_values(["GVKEY", "avail", "qkey"]).reset_index(drop=True)
Q["cum"] = Q.groupby("GVKEY")["qkey"].cummax()
Qlast = Q.drop_duplicates(["GVKEY", "avail"], keep="last")[["GVKEY", "avail", "cum"]]
Qlast = Qlast.sort_values("avail").reset_index(drop=True)
Qrec = Q[["GVKEY", "qkey", "avail", "dlcq", "dlttq", "fx"]].rename(
    columns={"GVKEY": "gvkey", "qkey": "cum", "avail": "q_avail", "dlcq": "q_dlc", "dlttq": "q_dltt", "fx": "q_fx"})
Qlast = Qlast.rename(columns={"GVKEY": "gvkey"})

# ---------------- Base ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["m"] = midx(link["date"]).astype("int64")
link = link.drop_duplicates(["cusip", "m"]).reset_index(drop=True)
link["rid"] = np.arange(len(link))

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap", "sd_E", "mu_E"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["m"] = midx(eq["date"]).astype("int64")
eq = eq.drop_duplicates(["cusip", "m"]).drop(columns="date")
base = link.merge(eq, on=["cusip", "m"], how="left")
base["me_date"] = (pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp("M")).values \
    if False else np.nan

has = base["gvkey"].notna()
b = base.loc[has, ["rid", "gvkey", "m"]].copy()
b["gvkey"] = b["gvkey"].astype("int64")

# annual asof
b["okey"] = b["m"] * 10000 + 9999
b = b.sort_values("okey")
b = pd.merge_asof(b, A.sort_values("key"), left_on="okey", right_on="key", by="gvkey", direction="backward")
ok = b["a_avail"].notna() & (b["m"] <= b["a_avail"] + 11)
for c in ["a_dlc", "a_dltt", "a_fx"]:
    b.loc[~ok, c] = np.nan

# quarterly asof
b = b.sort_values("m")
b = pd.merge_asof(b, Qlast.sort_values("avail"), left_on="m", right_on="avail", by="gvkey", direction="backward")
b = b.merge(Qrec, on=["gvkey", "cum"], how="left")
okq = b["q_avail"].notna() & (b["m"] <= b["q_avail"] + 5)
for c in ["q_dlc", "q_dltt", "q_fx"]:
    b.loc[~okq, c] = np.nan

# default points
qdlc = b["q_dlc"]
sub = qdlc.isna() & b["q_dltt"].notna()
qdlc = qdlc.where(~sub, b["a_dlc"])
qsum = qdlc.fillna(0) + 0.5 * b["q_dltt"].fillna(0)
qsum = qsum.where(qdlc.notna() | b["q_dltt"].notna())
dpq = qsum * b["q_fx"]
asum = b["a_dlc"].fillna(0) + 0.5 * b["a_dltt"].fillna(0)
asum = asum.where(b["a_dlc"].notna() | b["a_dltt"].notna())
dpa = asum * b["a_fx"]
dp = dpq.where(dpq.notna() & (dpq > 0), dpa)
dp = dp.where(dp > 0)
b["dp"] = dp

res = base.merge(b[["rid", "dp"]], on="rid", how="left")
E = res["mcap"] / 1000.0
E = E.where(E > 0)
sd = res["sd_E"]
mu = res["mu_E"]
D = res["dp"]
sdd = 0.05 + 0.25 * sd
sa = (E * sd + D * sdd) / (E + D)
sa = sa.where(sa > 0)
dd = (np.log((E + D) / D) + mu - sa ** 2 / 2) / sa
dd = dd.replace([np.inf, -np.inf], np.nan)

dates = (pd.to_datetime(res["date"]).dt.to_period("M").dt.to_timestamp() + pd.offsets.MonthEnd(0))
out = pd.DataFrame({"cusip": res["cusip"].astype(str),
                    "date": dates.astype("datetime64[ns]"),
                    "value": dd.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
