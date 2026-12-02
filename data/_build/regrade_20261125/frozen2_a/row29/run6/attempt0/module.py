import re
import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- panel ----------
p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ret_vw"] = p["ret_vw"].astype("float64")
p["m"] = p["date"].dt.year * 12 + p["date"].dt.month - 1
p = p.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

m0, m1 = int(p["m"].min()), int(p["m"].max())
months = np.arange(m0 - 2, m1 + 1)  # extra months for lags
T = len(months)

# ---------- Fama-French ----------
rows = []
with open(IN + "ff_factors.csv", "r") as f:
    started = False
    for line in f:
        parts = [x.strip() for x in line.strip().split(",")]
        if re.fullmatch(r"\d{6}", parts[0] if parts else ""):
            started = True
            rows.append(parts[:5])
        elif started:
            break
ff = pd.DataFrame(rows, columns=["key", "mkt", "smb", "hml", "rf"])
for c in ["mkt", "smb", "hml", "rf"]:
    ff[c] = pd.to_numeric(ff[c], errors="coerce") / 100.0
ff["m"] = ff["key"].str[:4].astype(int) * 12 + ff["key"].str[4:].astype(int) - 1
ff = ff.drop_duplicates("m").set_index("m")

# ---------- DEF / TERM ----------
dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "def_", "term"])
dt["date"] = pd.to_datetime(dt["date"])
dt["m"] = dt["date"].dt.year * 12 + dt["date"].dt.month - 1
dt = dt.drop_duplicates("m").set_index("m")

# ---------- VIX: monthly change in month-end close ----------
v = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
v["DATE"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
v = v.sort_values("DATE")
v["m"] = v["DATE"].dt.year * 12 + v["DATE"].dt.month - 1
vm = v.groupby("m")["CLOSE"].last()
vm = vm.reindex(np.arange(vm.index.min(), vm.index.max() + 1))
dvix = vm.diff()  # NaN when prior month missing

# ---------- regressor matrix ----------
X = pd.DataFrame(index=months)
X["const"] = 1.0
X["mkt"] = ff["mkt"].reindex(months).values
X["smb"] = ff["smb"].reindex(months).values
X["hml"] = ff["hml"].reindex(months).values
X["def"] = dt["def_"].reindex(months).values
X["term"] = dt["term"].reindex(months).values
X["vix"] = dvix.reindex(months).values
X["vixlag"] = dvix.reindex(months - 1).values
Xv = X.values.astype(float)
valid_x = ~np.isnan(Xv).any(axis=1)
# standardise columns (except const) for numerical stability
scale = np.ones(Xv.shape[1])
for j in range(1, Xv.shape[1]):
    s = np.nanstd(Xv[:, j])
    scale[j] = s if s > 0 else 1.0
Xs = Xv / scale
Xs = np.where(valid_x[:, None], Xs, 0.0)
K = Xs.shape[1]

# ---------- return matrix ----------
codes, uniq = pd.factorize(p["cusip"])
B = len(uniq)
R = np.full((B, T), np.nan)
ti = (p["m"].values - months[0]).astype(int)
R[codes, ti] = p["ret_vw"].values

out_val = np.full(len(p), np.nan)
p_t = ti
order = np.argsort(p_t, kind="stable")
bounds = np.searchsorted(p_t[order], np.arange(T + 1))

for t in range(T):
    idx = order[bounds[t]:bounds[t + 1]]
    if len(idx) == 0 or t < 2:
        continue
    lo = max(0, t - 59)
    bi = codes[idx]
    Rw = R[bi, lo:t + 1]
    Xw = Xs[lo:t + 1]
    vw = valid_x[lo:t + 1]
    M = (~np.isnan(Rw)) & vw[None, :]
    n = M.sum(1)
    ok = n >= 12
    if not ok.any():
        continue
    Mf = M[ok].astype(float)
    Rz = np.where(M[ok], Rw[ok], 0.0)
    XX = (Xw[:, :, None] * Xw[:, None, :]).reshape(len(Xw), K * K)
    A = (Mf @ XX).reshape(-1, K, K)
    c = Rz @ Xw
    beta = np.einsum("bij,bj->bi", np.linalg.pinv(A, rcond=1e-10, hermitian=True), c)
    beta = beta / scale[None, :]
    val = beta[:, 6] + beta[:, 7]
    tmp = np.full(len(idx), np.nan)
    tmp[ok] = val
    out_val[idx] = tmp

res = pd.DataFrame({
    "cusip": p["cusip"].astype(str).values,
    "date": p["date"].values.astype("datetime64[ns]"),
    "value": out_val.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
