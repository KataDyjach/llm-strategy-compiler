import numpy as np
import pandas as pd

INP = "/inputs/"


def mi_of(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


# ---------------- FX ----------------
fx = pd.read_parquet(INP + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["mi"] = mi_of(pd.to_datetime(fx["datadate"], errors="coerce"))
fx = fx.dropna(subset=["mi"])
fxw = fx.groupby(["mi", "tocurm"])["exratm"].first().unstack()  # first observed per month/currency


def fx_usd(mi, cur):
    """USD per unit of currency, at month index mi (arrays)."""
    mi = np.asarray(mi)
    cur = pd.Series(cur).fillna("").astype(str).str.upper().values
    out = np.full(len(mi), np.nan)
    usd = fxw["USD"].reindex(mi).values if "USD" in fxw.columns else np.full(len(mi), np.nan)
    for c in np.unique(cur):
        m = cur == c
        if c == "USD":
            out[m] = 1.0
        elif c == "":
            continue
        elif c == "GBP":
            out[m] = usd[m]
        elif c in fxw.columns:
            out[m] = usd[m] / fxw[c].reindex(mi[m]).values
    return out


# ---------------- Annual ----------------
a_main = pd.read_parquet(INP + "ccm_annual.parquet",
                         columns=["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"])
a_main["curncd"] = "USD"
a_d1 = pd.read_parquet(INP + "ccm_annual_d1.parquet",
                       columns=["GVKEY", "datadate", "fyear", "curncd", "cogs", "xt", "dlc", "dltt"])
a_d1["curncd"] = a_d1["curncd"].fillna("CAD")
d1g = set(a_d1["GVKEY"].unique())
a_main = a_main[~a_main["GVKEY"].isin(d1g)]
ann = pd.concat([a_main, a_d1], ignore_index=True)
ann["ord"] = np.arange(len(ann))
ann["dd"] = pd.to_datetime(ann["datadate"], errors="coerce")
ann = ann.dropna(subset=["dd", "fyear"])
ann["prio"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "prio", "dd", "ord"])
g = ann.groupby(["GVKEY", "fyear"])
A = g[["dlc", "dltt", "curncd"]].first()
A["dd"] = g["dd"].max()
A = A.reset_index()
A["avail_mi"] = mi_of(A["dd"]) + 6
A["fx"] = fx_usd(mi_of(A["dd"]).values, A["curncd"].values)
A = A.sort_values(["GVKEY", "avail_mi", "fyear"]).drop_duplicates(["GVKEY", "avail_mi"], keep="last")
A = A.rename(columns={"GVKEY": "gvkey", "dlc": "a_dlc", "dltt": "a_dltt", "fx": "a_fx",
                      "avail_mi": "a_avail"})[["gvkey", "a_avail", "a_dlc", "a_dltt", "a_fx"]]
A["gvkey"] = A["gvkey"].astype("int64")

# ---------------- Quarterly ----------------
q_main = pd.read_parquet(INP + "ccm_quarterly.parquet",
                         columns=["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "dlcq", "dlttq"])
q_main["curncdq"] = "USD"
q_d1 = pd.read_parquet(INP + "ccm_quarterly_d1.parquet",
                       columns=["GVKEY", "datadate", "fyearq", "fqtr", "curncdq", "rdq", "cogsq", "dlttq"])
q_d1["dlcq"] = np.nan
q_d1["curncdq"] = q_d1["curncdq"].fillna("CAD")
qd1g = set(q_d1["GVKEY"].unique())
q_main = q_main[~q_main["GVKEY"].isin(qd1g)]
q = pd.concat([q_main, q_d1], ignore_index=True)
q["ord"] = np.arange(len(q))
q["dd"] = pd.to_datetime(q["datadate"], errors="coerce")
q = q.dropna(subset=["dd", "fyearq", "fqtr"])
q["prio"] = np.where(q["cogsq"].notna(), 0, 1)
q = q.sort_values(["GVKEY", "dd", "prio", "ord"])
g = q.groupby(["GVKEY", "dd"])
Q = g[["fyearq", "fqtr", "rdq", "dlcq", "dlttq", "curncdq"]].first()
Q = Q.reset_index()
Q["rdq_d"] = pd.to_datetime(Q["rdq"], errors="coerce")
use_rdq = Q["rdq_d"].notna() & (Q["rdq_d"] >= Q["dd"])
Q["avail_mi"] = np.where(use_rdq, mi_of(Q["rdq_d"].fillna(Q["dd"])), mi_of(Q["dd"]) + 4)
Q["fx"] = fx_usd(mi_of(Q["dd"]).values, Q["curncdq"].values)
Q["gvkey"] = Q["GVKEY"].astype("int64")
Q = Q.sort_values(["fyearq", "fqtr", "dd", "gvkey"], kind="mergesort")
# order key: 4*fy+fq then dd
Q["o1"] = 4 * Q["fyearq"] + Q["fqtr"]
Q = Q.sort_values(["o1", "dd", "gvkey"]).reset_index(drop=True)
Q["rank"] = np.arange(len(Q))
r_dlcq = Q["dlcq"].values
r_dlttq = Q["dlttq"].values
r_fx = Q["fx"].values
r_av = Q["avail_mi"].values
Qs = Q[["gvkey", "avail_mi", "rank"]].sort_values(["gvkey", "avail_mi"])
Qs["cm"] = Qs.groupby("gvkey")["rank"].cummax()
Qs = Qs.drop_duplicates(["gvkey", "avail_mi"], keep="last")[["gvkey", "avail_mi", "cm"]]
Qs = Qs.sort_values("avail_mi")

# ---------------- Panel ----------------
eq = pd.read_parquet(INP + "supplied_equity.parquet")
eq["cn"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
eq["mi"] = mi_of(eq["date"])
lk = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cn"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["mi"] = mi_of(pd.to_datetime(lk["date"]))
lk = lk.dropna(subset=["gvkey"]).drop_duplicates(["cn", "mi"])[["cn", "mi", "gvkey"]]
lk["gvkey"] = lk["gvkey"].astype("int64")
eq = eq.merge(lk, on=["cn", "mi"], how="left")

P = eq.loc[eq["gvkey"].notna(), ["gvkey", "mi"]].drop_duplicates()
P["gvkey"] = P["gvkey"].astype("int64")
P = P.sort_values("mi").reset_index(drop=True)

# annual selection
P = pd.merge_asof(P, A.sort_values("a_avail"), left_on="mi", right_on="a_avail", by="gvkey",
                  direction="backward")
okA = P["a_avail"].notna() & ((P["mi"] - P["a_avail"]) <= 11)
for c in ["a_dlc", "a_dltt", "a_fx"]:
    P.loc[~okA, c] = np.nan

# quarterly selection
P = P.sort_values("mi").reset_index(drop=True)
P = pd.merge_asof(P, Qs, left_on="mi", right_on="avail_mi", by="gvkey", direction="backward")
cm = P["cm"].values
has = ~np.isnan(cm)
idx = np.where(has, cm, 0).astype("int64")
if len(Q) > 0:
    sel_av = r_av[idx]
    okQ = has & ((P["mi"].values - sel_av) <= 5)
    q_dlc = np.where(okQ, r_dlcq[idx], np.nan)
    q_dltt = np.where(okQ, r_dlttq[idx], np.nan)
    q_fx = np.where(okQ, r_fx[idx], np.nan)
else:
    q_dlc = q_dltt = q_fx = np.full(len(P), np.nan)


def default_point(dlc, dltt):
    dlc = np.asarray(dlc, float)
    dltt = np.asarray(dltt, float)
    s = np.where(np.isnan(dlc), 0.0, dlc) + 0.5 * np.where(np.isnan(dltt), 0.0, dltt)
    return np.where(np.isnan(dlc) & np.isnan(dltt), np.nan, s)


# quarterly default point with substitution
a_dlc = P["a_dlc"].values
q_dlc_eff = np.where(np.isnan(q_dlc) & ~np.isnan(q_dltt), a_dlc, q_dlc)
dpq = default_point(q_dlc_eff, q_dltt) * q_fx
dpa = default_point(P["a_dlc"].values, P["a_dltt"].values) * P["a_fx"].values
bad = np.isnan(dpq) | (dpq <= 0)
dp = np.where(bad, dpa, dpq)
dp = np.where(~np.isnan(dp) & (dp > 0), dp, np.nan)
P["dp"] = dp
P = P[["gvkey", "mi", "dp"]]

eq = eq.merge(P, on=["gvkey", "mi"], how="left") if False else eq
eqg = eq["gvkey"]
tmp = eq[["gvkey", "mi"]].copy()
tmp["gvkey"] = tmp["gvkey"].astype("float64")
P2 = P.copy()
P2["gvkey"] = P2["gvkey"].astype("float64")
dp_all = tmp.merge(P2, on=["gvkey", "mi"], how="left")["dp"].values

E = eq["mcap"].values.astype(float) / 1000.0
sd = eq["sd_E"].values.astype(float)
mu = eq["mu_E"].values.astype(float)
E = np.where(E == 0, np.nan, E)
with np.errstate(all="ignore"):
    sdd = 0.05 + 0.25 * sd
    sa = (E * sd + dp_all * sdd) / (E + dp_all)
    dd_ = (np.log((E + dp_all) / dp_all) + mu - sa ** 2 / 2) / sa
dd_ = np.where(np.isfinite(dd_), dd_, np.nan)
dd_ = np.where(E > 0, dd_, np.nan)

out = pd.DataFrame({"cusip": eq["cusip"].astype(str).values,
                    "date": eq["date"].values.astype("datetime64[ns]"),
                    "value": dd_.astype("float64")})
out = out.drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
