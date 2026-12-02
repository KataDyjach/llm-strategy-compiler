import numpy as np
import pandas as pd
import re
import os

IN = "/inputs/"

# ---------------- panel ----------------
p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ret_vw"] = p["ret_vw"].astype("float64")
p["date"] = p["date"] + pd.offsets.MonthEnd(0)
p = p.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# ---------------- FF factors ----------------
rows = []
with open(IN + "ff_factors.csv") as f:
    for line in f:
        if line.strip().lower().startswith("annual"):
            break
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 5 and re.fullmatch(r"\d{6}", parts[0]):
            rows.append([parts[0]] + [float(x) for x in parts[1:5]])
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml", "rf"])
ff["date"] = pd.to_datetime(ff["ym"], format="%Y%m") + pd.offsets.MonthEnd(0)
ff = ff.set_index("date")[["mkt", "smb", "hml"]] / 100.0

# ---------------- DEF / TERM ----------------
dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "def_", "term"])
dt["date"] = pd.to_datetime(dt["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
dt = dt.drop_duplicates("date", keep="last").set_index("date")[["def_", "term"]]

# ---------------- VIX: monthly change in month-end close (points) ----------------
v = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
v["DATE"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
v = v.sort_values("DATE")
v["me"] = v["DATE"] + pd.offsets.MonthEnd(0)
vm = v.groupby("me")["CLOSE"].last()

# ---------------- calendar ----------------
cal = pd.date_range(p["date"].min() - pd.offsets.MonthEnd(2), p["date"].max(), freq="ME")
vm = vm.reindex(cal)
dvix = vm.diff()  # change vs previous calendar month-end (NaN if gap)
X = pd.DataFrame(index=cal)
X = X.join(ff).join(dt)
X["vix"] = dvix
X["vix_l"] = dvix.shift(1)
cols = ["mkt", "smb", "hml", "def_", "term", "vix", "vix_l"]
X = X[cols]
Xv = X.values.astype(float)
rowok = ~np.isnan(Xv).any(axis=1)
Xv0 = np.where(rowok[:, None], Xv, 0.0)
# standardize for conditioning
mu = np.nanmean(Xv[rowok], axis=0)
sd = np.nanstd(Xv[rowok], axis=0)
sd[sd == 0] = 1.0
Z = np.where(rowok[:, None], (Xv0 - mu) / sd, 0.0)
Z = np.hstack([np.ones((len(cal), 1)), Z])  # constant + 7
K = Z.shape[1]

# ---------------- return matrix ----------------
cus_codes, cus_u = pd.factorize(p["cusip"])
t_idx = cal.get_indexer(p["date"])
N = len(cus_u)
T = len(cal)
R = np.full((T, N), np.nan)
R[t_idx, cus_codes] = p["ret_vw"].values

W = 60
MINOBS = 12
B = np.full((T, N), np.nan)
iu = np.arange(K)
for j in range(T):
    lo = max(0, j - W + 1)
    Zw = Z[lo:j + 1]
    ok = rowok[lo:j + 1]
    Rw = R[lo:j + 1]
    M = (~np.isnan(Rw)) & ok[:, None]
    nobs = M.sum(0)
    sel = np.where(nobs >= MINOBS)[0]
    if len(sel) == 0:
        continue
    Ms = M[:, sel].astype(float)
    Ys = np.where(M[:, sel], Rw[:, sel], 0.0)
    ZZ = (Zw[:, :, None] * Zw[:, None, :]).reshape(len(Zw), K * K)
    XtX = (Ms.T @ ZZ).reshape(len(sel), K, K)
    Xty = Ys.T @ Zw
    try:
        beta = np.linalg.solve(XtX, Xty[:, :, None])[:, :, 0]
        bad = ~np.isfinite(beta).all(axis=1)
    except np.linalg.LinAlgError:
        beta = np.full((len(sel), K), np.nan)
        bad = np.ones(len(sel), bool)
    if bad.any():
        pi = np.linalg.pinv(XtX[bad], hermitian=True)
        beta[bad] = np.einsum("nij,nj->ni", pi, Xty[bad])
    # indices: 0 const, 1..7 -> mkt,smb,hml,def,term,vix,vix_l ; vix=6, vix_l=7
    bv = beta[:, 6] / sd[5] + beta[:, 7] / sd[6]
    B[j, sel] = bv

val = B[t_idx, cus_codes]
out = pd.DataFrame({"cusip": p["cusip"].astype(str).values,
                    "date": p["date"].values.astype("datetime64[ns]"),
                    "value": val.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
