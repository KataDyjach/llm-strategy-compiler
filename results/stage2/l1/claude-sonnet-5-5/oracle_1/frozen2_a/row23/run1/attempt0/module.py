import numpy as np
import pandas as pd

IN = "/inputs/"


def mnum(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


# ---------- FX: USD per CAD at month end ----------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx.tocurm.isin(["USD", "CAD"])].copy()
fx["m"] = mnum(fx.datadate)
fxp = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="last").sort_index()
fxp = fxp.reindex(range(int(fxp.index.min()), int(fxp.index.max()) + 1)).ffill()
cad_usd = (fxp["USD"] / fxp["CAD"])


def to_usd_factor(m, cur):
    f = cad_usd.reindex(m.values).values
    f = np.where(np.asarray(cur) == "USD", 1.0, f)
    return f


def build_frontier(df, u_col, span):
    """df: gvkey, dd (month int), u (month int), values. Keep records that are newest by dd."""
    df = df.sort_values(["gvkey", u_col, "dd"]).reset_index(drop=True)
    cm = df.groupby("gvkey")["dd"].cummax()
    prev = cm.groupby(df["gvkey"]).shift(1)
    keep = prev.isna() | (df["dd"] > prev)
    out = df[keep].copy()
    out["u"] = out[u_col]
    out["exp"] = out["u"] + span - 1
    return out.sort_values(["u", "gvkey"]).reset_index(drop=True)


# ---------- annual ----------
ac = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=ac)
a1["cur"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=ac + ["curncd"])
a2["cur"] = a2["curncd"].fillna("CAD")
a2 = a2.drop(columns="curncd")
a = pd.concat([a1, a2], ignore_index=True)
pr = {"P": 0, "C": 1, "J": 2, "N": 3}
a["pr"] = a["LINKPRIM"].map(pr).fillna(4)
a["src"] = np.r_[np.zeros(len(a1)), np.ones(len(a2))]
a = a.sort_values(["GVKEY", "datadate", "src", "pr"])
a = a.groupby(["GVKEY", "datadate"], as_index=False).first()
a["gvkey"] = a["GVKEY"].astype("int64")
a["dd"] = mnum(a["datadate"])
f = to_usd_factor(a["dd"], a["cur"])
a["Fa"] = (a["dlc"] + 0.5 * a["dltt"]) * f
a["u"] = a["dd"] + 6
a = a[["gvkey", "dd", "u", "Fa"]]
af = build_frontier(a, "u", 12)

# ---------- quarterly ----------
qc = ["GVKEY", "datadate", "rdq", "dlttq"]
q1 = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=qc + ["dlcq"])
q1["cur"] = "USD"
q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=qc + ["curncdq"])
q2["dlcq"] = np.nan
q2["cur"] = q2["curncdq"].fillna("CAD")
q2 = q2.drop(columns="curncdq")
q = pd.concat([q1, q2], ignore_index=True)
q = q.groupby(["GVKEY", "datadate"], as_index=False, sort=True).first() if False else q
q["src"] = np.r_[np.zeros(len(q1)), np.ones(len(q2))]
q = q.sort_values(["GVKEY", "datadate", "src"])
q = q.groupby(["GVKEY", "datadate"], as_index=False).first()
q["gvkey"] = q["GVKEY"].astype("int64")
qd = pd.to_datetime(q["datadate"])
rd = pd.to_datetime(q["rdq"], errors="coerce")
q["dd"] = (qd.dt.year * 12 + qd.dt.month - 1).astype("int64")
use_r = rd.notna() & (rd >= qd)
rm = (rd.dt.year * 12 + rd.dt.month - 1)
q["u"] = np.where(use_r, rm, q["dd"] + 4).astype("int64")
f = to_usd_factor(q["dd"], q["cur"])
q["Fq"] = (q["dlcq"] + 0.5 * q["dlttq"]) * f
q = q[["gvkey", "dd", "u", "Fq"]]
qf = build_frontier(q, "u", 6)

# ---------- panel ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["m"] = mnum(lk["date"])
lk = lk[["cusip", "m", "gvkey"]]

eq = pd.read_parquet(IN + "supplied_equity.parquet")
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["m"] = mnum(eq["date"])
eq = eq.drop_duplicates(["cusip", "m"])
lk = lk.drop_duplicates(["cusip", "m"])
p = eq.merge(lk, on=["cusip", "m"], how="left")
p["gvkey"] = p["gvkey"].astype("Int64")
p["row"] = np.arange(len(p))

valid = p[p["gvkey"].notna()][["row", "gvkey", "m"]].copy()
valid["gvkey"] = valid["gvkey"].astype("int64")
valid = valid.sort_values("m")


def attach(valid, fr, col, span):
    r = fr[["gvkey", "u", "exp", col]].sort_values("u")
    mm = pd.merge_asof(valid, r, left_on="m", right_on="u", by="gvkey", direction="backward")
    ok = mm["m"] <= mm["exp"]
    return pd.Series(np.where(ok, mm[col], np.nan), index=mm["row"].values)


Fa = attach(valid, af, "Fa", 12)
Fq = attach(valid, qf, "Fq", 6)
p["Fa"] = Fa.reindex(p["row"].values).values
p["Fq"] = Fq.reindex(p["row"].values).values
F = p["Fq"].where(p["Fq"].notna(), p["Fa"])

E = p["mcap"].values / 1000.0  # millions USD
sE = p["sd_E"].values
mu = p["mu_E"].values
F = F.values
with np.errstate(all="ignore"):
    V = E + F
    sV = E / V * sE + F / V * (0.05 + 0.25 * sE)
    dd = (np.log(V / F) + mu - 0.5 * sV ** 2) / sV
bad = ~((E > 0) & (F > 0) & (sE > 0) & (sV > 0) & np.isfinite(mu))
dd = np.where(bad | ~np.isfinite(dd), np.nan, dd)

out = pd.DataFrame({
    "cusip": p["cusip"].astype(str).values,
    "date": (pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)).values.astype("datetime64[ns]"),
    "value": dd.astype("float64"),
})
out = out.drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
