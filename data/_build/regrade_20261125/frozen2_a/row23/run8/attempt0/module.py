import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def first_nonnull(df, keys, prio_col=None):
    if prio_col is not None:
        df = df.sort_values(prio_col, kind="mergesort")
    return df.groupby(keys, as_index=False).first()


# ---------------- FX: USD per CAD by month index ----------------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])].copy()
fx["m"] = midx(pd.to_datetime(fx["datadate"]))
fxp = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="last")
allm = np.arange(fxp.index.min(), fxp.index.max() + 1)
fxp = fxp.reindex(allm).ffill()
usd_per_cad = (fxp["USD"] / fxp["CAD"])


def cad_rate(m):
    return usd_per_cad.reindex(m).values


def debt(dlc, dltt):
    both_na = dlc.isna() & dltt.isna()
    d = dlc.fillna(0.0) + dltt.fillna(0.0)
    return d.where(~both_na)


# ---------------- Annual ----------------
a1 = pd.read_parquet(IN + "ccm_annual.parquet",
                     columns=["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"])
a1["cad"] = False
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                     columns=["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"])
a2["cad"] = True
ann = pd.concat([a1, a2], ignore_index=True)
ann["prio"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = first_nonnull(ann.drop(columns=["LINKPRIM"]), ["GVKEY", "datadate", "cad"], "prio")
ann["dt"] = pd.to_datetime(ann["datadate"])
ann["dm"] = midx(ann["dt"])
ann["debt_a"] = debt(ann["dlc"], ann["dltt"]) * 1000.0
ann.loc[ann["cad"], "debt_a"] = ann.loc[ann["cad"], "debt_a"] * cad_rate(ann.loc[ann["cad"], "dm"])
ann = ann.sort_values(["GVKEY", "dm"]).drop_duplicates(["GVKEY", "dm"], keep="first")
ann["start"] = ann["dm"] + 6
ann["end"] = ann["dm"] + 17
ann = ann[["GVKEY", "start", "end", "debt_a"]].sort_values("start")

# ---------------- Quarterly ----------------
q1 = pd.read_parquet(IN + "ccm_quarterly.parquet",
                     columns=["GVKEY", "datadate", "rdq", "dlcq", "dlttq"])
q1["cad"] = False
q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                     columns=["GVKEY", "datadate", "rdq", "dlttq"])
q2["cad"] = True
q2["dlcq"] = np.nan
qtr = pd.concat([q1, q2], ignore_index=True)
qtr = qtr.groupby(["GVKEY", "datadate", "cad"], as_index=False).first()
qtr["dt"] = pd.to_datetime(qtr["datadate"])
qtr["rd"] = pd.to_datetime(qtr["rdq"], errors="coerce")
qtr["dm"] = midx(qtr["dt"])
ok = qtr["rd"].notna() & (qtr["rd"] >= qtr["dt"])
qtr["start"] = np.where(ok, midx(qtr["rd"].fillna(qtr["dt"])), qtr["dm"] + 4)
qtr["start"] = qtr["start"].astype("int64")
d = debt(qtr["dlcq"], qtr["dlttq"]) * 1000.0
d[qtr["cad"]] = np.nan  # no current-debt column -> incomplete, fall back to annual
qtr["debt_q"] = d
qtr = qtr.sort_values(["GVKEY", "dm", "start"]).drop_duplicates(["GVKEY", "dm"], keep="first")
# drop quarters dominated by a newer quarter that became usable no later
qtr = qtr.sort_values(["GVKEY", "dm"])
sufmin = (qtr.iloc[::-1].groupby("GVKEY")["start"].cummin().iloc[::-1])
nxt = sufmin.groupby(qtr["GVKEY"]).shift(-1)
qtr = qtr[nxt.isna() | (qtr["start"] < nxt)]
qtr["end"] = qtr["start"] + 5
qtr = qtr[["GVKEY", "start", "end", "debt_q"]].sort_values("start")

# ---------------- Panel ----------------
eq = pd.read_parquet(IN + "supplied_equity.parquet")
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["m"] = midx(pd.to_datetime(eq["date"]))
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["m"] = midx(pd.to_datetime(lk["date"]))
lk = lk.drop(columns=["date"]).drop_duplicates(["cusip", "m"])
eq = eq.drop_duplicates(["cusip", "m"])
p = eq.merge(lk, on=["cusip", "m"], how="left")
p["GVKEY"] = p["gvkey"]
p = p.drop(columns=["gvkey"])
p = p.reset_index(drop=True)
p["rid"] = np.arange(len(p))

have = p[p["GVKEY"].notna()][["rid", "GVKEY", "m"]].copy()
have["GVKEY"] = have["GVKEY"].astype("int64")
have = have.sort_values("m")


def asof(have, tab, col):
    r = pd.merge_asof(have, tab, left_on="m", right_on="start", by="GVKEY",
                      direction="backward")
    r[col] = r[col].where(r["m"] <= r["end"])
    return r.set_index("rid")[col]


da = asof(have, ann, "debt_a")
dq = asof(have, qtr, "debt_q")
p["debt_a"] = p["rid"].map(da)
p["debt_q"] = p["rid"].map(dq)
p["D"] = p["debt_q"].where(p["debt_q"].notna(), p["debt_a"])

E = p["mcap"].astype(float)
D = p["D"].astype(float)
sE = p["sd_E"].astype(float)
mu = p["mu_E"].astype(float)
valid = (E > 0) & (D > 0) & (sE > 0) & mu.notna()
V = E + D
sV = E / V * sE + D / V * (0.05 + 0.25 * sE)
dd = (np.log(V / D) + mu - 0.5 * sV ** 2) / sV
val = dd.where(valid)
val = val.replace([np.inf, -np.inf], np.nan)

out = pd.DataFrame({
    "cusip": p["cusip"].astype(str),
    "date": pd.to_datetime(p["date"]).astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
out = out.drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
