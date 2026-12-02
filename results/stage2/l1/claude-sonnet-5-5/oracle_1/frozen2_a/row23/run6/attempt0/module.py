import numpy as np
import pandas as pd

IN = "/inputs/"


def mi_from_str(s):
    d = pd.to_datetime(s, errors="coerce")
    return (d.dt.year * 12 + d.dt.month - 1)


# ---------- FX: USD per CAD by month index ----------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx.tocurm.isin(["USD", "CAD"])].copy()
fx["mi"] = mi_from_str(fx["datadate"])
pv = fx.pivot_table(index="mi", columns="tocurm", values="exratm", aggfunc="last")
usd_per_cad = (pv["USD"] / pv["CAD"]).dropna().sort_index()
full_idx = np.arange(int(usd_per_cad.index.min()), int(usd_per_cad.index.max()) + 1)
usd_per_cad = usd_per_cad.reindex(full_idx).ffill()


def cad_rate(mi):
    r = usd_per_cad.reindex(mi.values).values
    # months beyond range: use nearest
    r = np.where(np.isnan(r),
                 np.where(mi.values > full_idx[-1], usd_per_cad.iloc[-1], usd_per_cad.iloc[0]), r)
    return r


rank = {"P": 0, "C": 1, "J": 2, "N": 3}

# ---------- Annual ----------
cols_a = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols_a)
a1["cad"] = False
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols_a)
a2["cad"] = True
A = pd.concat([a1, a2], ignore_index=True)
A["rk"] = A["LINKPRIM"].map(rank).fillna(9)
A = A.sort_values(["GVKEY", "datadate", "cad", "rk"], kind="mergesort")
A = A.groupby(["GVKEY", "datadate"], as_index=False).first()
A["mi"] = mi_from_str(A["datadate"])
A = A.dropna(subset=["mi"])
A["mi"] = A["mi"].astype("int64")
debt = (A["dlc"] + A["dltt"]) * 1000.0
rate = np.where(A["cad"], cad_rate(A["mi"]), 1.0)
A["debtA"] = debt * rate
A["u"] = A["mi"] + 6
A = A[["GVKEY", "u", "debtA"]].sort_values("u")

# ---------- Quarterly ----------
q1 = pd.read_parquet(IN + "ccm_quarterly.parquet",
                     columns=["GVKEY", "datadate", "rdq", "dlcq", "dlttq"])
q1["cad"] = False
q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                     columns=["GVKEY", "datadate", "rdq", "dlttq"])
q2["dlcq"] = np.nan
q2["cad"] = True
Q = pd.concat([q1, q2], ignore_index=True)
Q = Q.sort_values(["GVKEY", "datadate", "cad"], kind="mergesort")
Q = Q.groupby(["GVKEY", "datadate"], as_index=False).first()
dd = pd.to_datetime(Q["datadate"], errors="coerce")
rd = pd.to_datetime(Q["rdq"], errors="coerce")
fallback = dd + pd.DateOffset(months=4)
usable = rd.where(rd.notna() & (rd >= dd), fallback)
Q["u"] = usable.dt.year * 12 + usable.dt.month - 1
Q["dmi"] = dd.dt.year * 12 + dd.dt.month - 1
Q = Q.dropna(subset=["u", "dmi"])
Q["u"] = Q["u"].astype("int64")
Q["dmi"] = Q["dmi"].astype("int64")
rate = np.where(Q["cad"], cad_rate(Q["dmi"]), 1.0)
Q["debtQ"] = (Q["dlcq"] + Q["dlttq"]) * 1000.0 * rate
# keep only records that are a new running max of quarter end (by usable order)
Q = Q.sort_values(["GVKEY", "u", "dmi"], kind="mergesort")
prevmax = Q.groupby("GVKEY")["dmi"].transform(lambda s: s.shift(1).cummax())
Q = Q[prevmax.isna() | (Q["dmi"] > prevmax)]
Q = Q[["GVKEY", "u", "debtQ"]].rename(columns={"u": "uq"})
Q["uq2"] = Q["uq"]
Q = Q.sort_values("uq")

# ---------- Equity and link ----------
eq = pd.read_parquet(IN + "supplied_equity.parquet")
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["m"] = (eq["date"].dt.year * 12 + eq["date"].dt.month - 1).astype("int64")
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["m"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")
lk = lk.drop_duplicates(["cusip", "m"])[["cusip", "m", "gvkey"]]
eq = eq.drop_duplicates(["cusip", "m"])
df = eq.merge(lk, on=["cusip", "m"], how="left")
df["gvkey"] = df["gvkey"].astype("Int64")

df["debt"] = np.nan
sub = df[df["gvkey"].notna()][["m", "gvkey"]].copy()
sub["GVKEY"] = sub["gvkey"].astype("int64")
sub["idx"] = sub.index
sub = sub.sort_values("m")

ma = pd.merge_asof(sub, A.rename(columns={"u": "u_a"}), left_on="m", right_on="u_a",
                   by="GVKEY", direction="backward")
ma["debtA"] = np.where(ma["m"] <= ma["u_a"] + 11, ma["debtA"], np.nan)
mq = pd.merge_asof(sub, Q, left_on="m", right_on="uq", by="GVKEY", direction="backward")
mq["debtQ"] = np.where(mq["m"] <= mq["uq"] + 5, mq["debtQ"], np.nan)

ma = ma.set_index("idx")
mq = mq.set_index("idx")
dq = mq["debtQ"].reindex(df.index)
da = ma["debtA"].reindex(df.index)
df["debt"] = dq.where(dq.notna(), da)

# ---------- Distance to default (naive Merton, Bharath-Shumway) ----------
E = df["mcap"].astype(float)
D = df["debt"].astype(float)
sE = df["sd_E"].astype(float)
mu = df["mu_E"].astype(float)
ok = (E > 0) & (D > 0) & (sE > 0) & mu.notna()
Ev = E.where(ok)
Dv = D.where(ok)
V = Ev + Dv
sD = 0.05 + 0.25 * sE
sV = Ev / V * sE + Dv / V * sD
val = (np.log(V / Dv) + (mu - 0.5 * sV ** 2)) / sV
val = val.replace([np.inf, -np.inf], np.nan)

date = (pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": date.values,
                    "value": val.astype("float64").values})
out = out.drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
