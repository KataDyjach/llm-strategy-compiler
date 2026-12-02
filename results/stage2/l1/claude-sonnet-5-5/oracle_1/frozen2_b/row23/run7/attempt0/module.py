import numpy as np
import pandas as pd

INP = "/inputs/"


def midx(s):
    s = pd.to_datetime(s, errors="coerce")
    return (s.dt.year * 12 + s.dt.month - 1)


def dp_calc(dlc, dltt):
    both_na = dlc.isna() & dltt.isna()
    v = dlc.fillna(0.0) + 0.5 * dltt.fillna(0.0)
    return v.where(~both_na)


# ---------------- FX ----------------
fx = pd.read_parquet(INP + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm", "fromcurm"])
fx = fx[fx["fromcurm"] == "GBP"].copy()
fx["m"] = midx(fx["datadate"])
fx = fx.dropna(subset=["m", "exratm"])
fx["tocurm"] = fx["tocurm"].astype(str).str.strip().str.upper()
wide = fx.groupby(["m", "tocurm"])["exratm"].first().unstack()
if "USD" in wide.columns:
    ratio = wide.rdiv(wide["USD"], axis=0)
    fxlong = ratio.stack().rename("fx").reset_index()
    fxlong.columns = ["m", "cur", "fx"]
else:
    fxlong = pd.DataFrame({"m": [], "cur": [], "fx": []})
fxlong["m"] = fxlong["m"].astype("int64")


def add_fx(df, mcol, ccol):
    out = df.merge(fxlong, how="left", left_on=[mcol, ccol], right_on=["m", "cur"], suffixes=("", "_fx"))
    f = out["fx"].values.copy()
    f = np.where(out[ccol].values == "USD", 1.0, f)
    out["fxv"] = f
    return out.drop(columns=[c for c in ["m_fx", "cur", "fx"] if c in out.columns])


# ---------------- Annual ----------------
def combine_annual(df, has_cur):
    df = df.reset_index(drop=True).copy()
    df["order"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"], errors="coerce")
    df = df.dropna(subset=["dd", "fyear"])
    df["pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "pri", "dd", "order"], kind="mergesort")
    items = ["dlc", "dltt"] + (["curncd"] if has_cur else [])
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    res = g[items].first()
    res["dd"] = g["dd"].max()
    return res.reset_index()


acols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
am = pd.read_parquet(INP + "ccm_annual.parquet", columns=acols)
ad = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=acols + ["curncd"])
d1g = set(ad["GVKEY"].unique())
am = am[~am["GVKEY"].isin(d1g)]
A1 = combine_annual(am, False)
A1["cur"] = "USD"
A2 = combine_annual(ad, True)
A2["cur"] = A2["curncd"].astype(object).where(A2["curncd"].notna(), "CAD")
A2["cur"] = A2["cur"].astype(str).str.strip().str.upper()
A2 = A2.drop(columns=["curncd"])
A = pd.concat([A1, A2], ignore_index=True)
A["dm"] = midx(A["dd"]).astype("int64")
A = add_fx(A, "dm", "cur")
A["avail_m"] = A["dm"] + 6
A = A.sort_values(["GVKEY", "avail_m", "fyear"], kind="mergesort")
A = A.drop_duplicates(["GVKEY", "avail_m"], keep="last")
A = A[["GVKEY", "avail_m", "dlc", "dltt", "fxv"]].rename(
    columns={"dlc": "a_dlc", "dltt": "a_dltt", "fxv": "a_fx", "avail_m": "a_avail"})
A["GVKEY"] = A["GVKEY"].astype("int64")

# ---------------- Quarterly ----------------
qm = pd.read_parquet(INP + "ccm_quarterly.parquet",
                     columns=["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlcq", "dlttq"])
qd = pd.read_parquet(INP + "ccm_quarterly_d1.parquet",
                     columns=["GVKEY", "datadate", "fyearq", "fqtr", "curncdq", "rdq", "cogsq", "dlttq"])
qd["dlcq"] = np.nan
q1g = set(qd["GVKEY"].unique())
qm = qm[~qm["GVKEY"].isin(q1g)].copy()
qm["curncdq"] = "USD"
Q = pd.concat([qm, qd[qm.columns]], ignore_index=True)
Q["order"] = np.arange(len(Q))
Q["dd"] = pd.to_datetime(Q["datadate"], errors="coerce")
Q["rd"] = pd.to_datetime(Q["rdq"], errors="coerce")
Q = Q.dropna(subset=["dd", "fyearq", "fqtr"])
Q["pri"] = np.where(Q["cogsq"].notna(), 0, 1)
Q = Q.sort_values(["GVKEY", "dd", "pri", "order"], kind="mergesort")
g = Q.groupby(["GVKEY", "dd"], sort=False)
QC = g[["dlcq", "dlttq", "rd", "curncdq"]].first()
QF = g[["fyearq", "fqtr"]].first()  # placeholder, replaced below
firstrec = Q.drop_duplicates(["GVKEY", "dd"], keep="first").set_index(["GVKEY", "dd"])[["fyearq", "fqtr"]]
QC = QC.join(firstrec).reset_index()
QC["cur"] = QC["curncdq"].astype(object).where(QC["curncdq"].notna(), "CAD")
QC["cur"] = QC["cur"].astype(str).str.strip().str.upper()
QC.loc[QC["GVKEY"].isin(set(qm["GVKEY"])) & ~QC["GVKEY"].isin(q1g), "cur"] = "USD"
QC["dm"] = midx(QC["dd"]).astype("int64")
QC = add_fx(QC, "dm", "cur")
valid_rd = QC["rd"].notna() & (QC["rd"] >= QC["dd"])
QC["avail_m"] = np.where(valid_rd, midx(QC["rd"]).fillna(0), QC["dm"] + 4).astype("int64")
QC["score"] = (4 * QC["fyearq"] + QC["fqtr"]).astype("float64") * 1e6 + \
    (QC["dd"].values.astype("datetime64[D]").astype("int64")).astype("float64")
QC = QC.sort_values(["GVKEY", "avail_m", "score"], kind="mergesort")
QC["cmax"] = QC.groupby("GVKEY")["score"].cummax()
QC = QC[QC["score"] >= QC["cmax"]]
QC = QC.drop_duplicates(["GVKEY", "avail_m"], keep="last")
QC = QC[["GVKEY", "avail_m", "dlcq", "dlttq", "fxv"]].rename(
    columns={"avail_m": "q_avail", "fxv": "q_fx"})
QC["GVKEY"] = QC["GVKEY"].astype("int64")

# ---------------- Observations ----------------
eq = pd.read_parquet(INP + "supplied_equity.parquet")
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
eq["m"] = midx(eq["date"]).astype("int64")
eq = eq.drop_duplicates(["cusip", "m"], keep="first").reset_index(drop=True)

lk = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["m"] = midx(lk["date"]).astype("int64")
lk = lk.drop_duplicates(["cusip", "m"], keep="first")[["cusip", "m", "gvkey"]]

obs = eq.merge(lk, how="left", on=["cusip", "m"])
obs["gvkey"] = obs["gvkey"].astype("Int64")
obs["rid"] = np.arange(len(obs))

sub = obs.loc[obs["gvkey"].notna(), ["rid", "gvkey", "m"]].copy()
sub["gvkey"] = sub["gvkey"].astype("int64")
sub = sub.sort_values("m", kind="mergesort")

A_s = A.sort_values("a_avail", kind="mergesort")
Q_s = QC.sort_values("q_avail", kind="mergesort")
sub = pd.merge_asof(sub, A_s, left_on="m", right_on="a_avail", left_by="gvkey", right_by="GVKEY")
sub = pd.merge_asof(sub.sort_values("m", kind="mergesort"), Q_s, left_on="m", right_on="q_avail",
                    left_by="gvkey", right_by="GVKEY", suffixes=("", "_q"))

a_ok = sub["a_avail"].notna() & ((sub["m"] - sub["a_avail"]) < 12)
q_ok = sub["q_avail"].notna() & ((sub["m"] - sub["q_avail"]) < 6)
a_dlc = sub["a_dlc"].where(a_ok)
a_dltt = sub["a_dltt"].where(a_ok)
a_fx = sub["a_fx"].where(a_ok)
q_dlc = sub["dlcq"].where(q_ok)
q_dlt = sub["dlttq"].where(q_ok)
q_fx = sub["q_fx"].where(q_ok)

# quarterly substitution
subst = q_ok & q_dlc.isna() & q_dlt.notna() & a_dlc.notna()
q_dlc = q_dlc.where(~subst, a_dlc)
q_amt = dp_calc(q_dlc, q_dlt) * q_fx
a_amt = dp_calc(a_dlc, a_dltt) * a_fx
use_q = q_amt.notna() & (q_amt > 0)
dpoint = q_amt.where(use_q, a_amt)
dpoint = dpoint.where(dpoint > 0)

sub["dpoint"] = dpoint.values
obs = obs.merge(sub[["rid", "dpoint"]], how="left", on="rid")

E = obs["mcap"] / 1000.0
E = E.where(E > 0)
sd = obs["sd_E"]
mu = obs["mu_E"]
D = obs["dpoint"]
sd_d = 0.05 + 0.25 * sd
sig_a = (E * sd + D * sd_d) / (E + D)
dd_val = (np.log((E + D) / D) + mu - sig_a ** 2 / 2.0) / sig_a
dd_val = dd_val.where(np.isfinite(dd_val) & (sig_a > 0))

out = pd.DataFrame({
    "cusip": obs["cusip"].astype(str),
    "date": obs["date"].astype("datetime64[ns]"),
    "value": dd_val.astype("float64"),
})
out = out.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
