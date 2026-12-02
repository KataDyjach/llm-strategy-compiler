import re
import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- panel ----------
p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ret_vw"] = p["ret_vw"].astype("float64")
p = p.drop_duplicates(["cusip", "date"], keep="last")
p = p.sort_values(["cusip", "date"]).reset_index(drop=True)
p["m"] = (p["date"].dt.year * 12 + p["date"].dt.month - 1).astype(np.int64)
bid = pd.factorize(p["cusip"])[0].astype(np.int64)
m = p["m"].values

# ---------- Fama-French ----------
rows = []
with open(IN + "ff_factors.csv", "r", errors="ignore") as f:
    for line in f:
        if line.strip().startswith("Annual"):
            break
        if re.match(r"^\s*\d{6}\s*,", line):
            parts = [x.strip() for x in line.strip().split(",")]
            rows.append(parts[:5])
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml", "rf"])
for c in ["mkt", "smb", "hml", "rf"]:
    ff[c] = pd.to_numeric(ff[c], errors="coerce") / 100.0
ym = ff["ym"].astype(int)
ff["m"] = (ym // 100) * 12 + (ym % 100) - 1
ff = ff.set_index("m")[["mkt", "smb", "hml"]]

# ---------- DEF / TERM ----------
dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "def_", "term"])
dt["date"] = pd.to_datetime(dt["date"])
dt["m"] = dt["date"].dt.year * 12 + dt["date"].dt.month - 1
dt = dt.drop_duplicates("m", keep="last").set_index("m")[["def_", "term"]]

# ---------- VIX ----------
v = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
v["DATE"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
v = v.sort_values("DATE")
v["m"] = v["DATE"].dt.year * 12 + v["DATE"].dt.month - 1
vm = v.groupby("m")["CLOSE"].last()
full = pd.RangeIndex(vm.index.min(), vm.index.max() + 1)
vm = vm.reindex(full)
dv = vm.diff()
vix = pd.DataFrame({"dvix": dv, "dvix_l": dv.shift(1)})

mon = ff.join(dt, how="outer").join(vix, how="outer")
mon = mon[["mkt", "smb", "hml", "def_", "term", "dvix", "dvix_l"]]
X = mon.reindex(m).values.astype(np.float64)
y = p["ret_vw"].values

n = len(p)
ok = np.isfinite(X).all(axis=1) & np.isfinite(y)

# standardize
K = 8
Z = np.empty((n, K))
Z[:, 0] = 1.0
mu = np.zeros(7); sd = np.ones(7)
for j in range(7):
    col = X[ok, j]
    mu[j] = col.mean(); sd[j] = col.std() if col.std() > 0 else 1.0
    Z[:, j + 1] = (X[:, j] - mu[j]) / sd[j]
ymu = y[ok].mean(); ysd = y[ok].std() if y[ok].std() > 0 else 1.0
ys = (y - ymu) / ysd
Z[~ok] = 0.0
ys[~ok] = 0.0

# cumulative sums
pairs = [(i, j) for i in range(K) for j in range(i, K)]
npair = len(pairs)
C = np.zeros((n + 1, npair + K))
for k, (i, j) in enumerate(pairs):
    np.cumsum(Z[:, i] * Z[:, j], out=C[1:, k])
for i in range(K):
    np.cumsum(Z[:, i] * ys, out=C[1:, npair + i])

key = bid * 100000 + m
start = np.searchsorted(key, key - 59, side="left")
end = np.arange(n) + 1

nobs = C[end, 0] - C[start, 0]   # pair (0,0) is sum of w
valid = np.where(nobs >= 12 - 1e-9)[0]

result = np.full(n, np.nan)
CH = 100000
for a in range(0, len(valid), CH):
    idx = valid[a:a + CH]
    S = C[end[idx]] - C[start[idx]]
    k_ = len(idx)
    A = np.empty((k_, K, K))
    for k, (i, j) in enumerate(pairs):
        A[:, i, j] = S[:, k]
        A[:, j, i] = S[:, k]
    b = S[:, npair:npair + K]
    try:
        beta = np.einsum("nij,nj->ni", np.linalg.pinv(A, rcond=1e-10, hermitian=True), b)
    except Exception:
        beta = np.full((k_, K), np.nan)
    # unscale: slope_j = beta_std * ysd / sd
    b_cur = beta[:, 6] * ysd / sd[5]
    b_lag = beta[:, 7] * ysd / sd[6]
    result[idx] = b_cur + b_lag

result[~np.isfinite(result)] = np.nan
out = pd.DataFrame({"cusip": p["cusip"].astype(str).values,
                    "date": p["date"].values.astype("datetime64[ns]"),
                    "value": result.astype(np.float64)})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
