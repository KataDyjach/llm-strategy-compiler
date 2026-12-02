import numpy as np
import pandas as pd

W = 60
MINOBS = 12

# ---------- panel ----------
p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ret_vw"] = p["ret_vw"].astype("float64")
p["per"] = p["date"].dt.year * 12 + p["date"].dt.month - 1
p = p.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

pmin, pmax = int(p["per"].min()), int(p["per"].max())
T = pmax - pmin + 1
periods = np.arange(pmin, pmax + 1)
def to_idx(per):
    return per - pmin

# ---------- Fama-French ----------
rows = []
with open("/inputs/ff_factors.csv", "r") as f:
    lines = f.read().splitlines()
for ln in lines[5:]:
    parts = [x.strip() for x in ln.split(",")]
    if len(parts) < 5 or not (parts[0].isdigit() and len(parts[0]) == 6):
        if rows:
            break
        continue
    rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml"])
ff["per"] = (ff["ym"] // 100) * 12 + (ff["ym"] % 100) - 1
for c in ["mkt", "smb", "hml"]:
    ff[c] = ff[c] / 100.0
ff = ff.set_index("per")

# ---------- DEF / TERM ----------
dt = pd.read_parquet("/inputs/supplied_def_term.parquet", columns=["date", "term", "def_"])
dt["date"] = pd.to_datetime(dt["date"])
dt["per"] = dt["date"].dt.year * 12 + dt["date"].dt.month - 1
dt = dt.drop_duplicates("per", keep="last").set_index("per")

# ---------- VIX ----------
v = pd.read_csv("/inputs/vix_history.csv", usecols=["DATE", "CLOSE"])
v["DATE"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
v = v.dropna(subset=["CLOSE"]).sort_values("DATE")
v["per"] = v["DATE"].dt.year * 12 + v["DATE"].dt.month - 1
vm = v.groupby("per")["CLOSE"].last()
full = np.arange(min(vm.index.min(), pmin - 1), max(vm.index.max(), pmax) + 1)
vm = vm.reindex(full)
vchg = (vm - vm.shift(1)) / 100.0
vlag = vchg.shift(1)

# ---------- regressor matrix ----------
X = np.full((T, 8), np.nan)
X[:, 0] = 1.0
X[:, 1] = ff["mkt"].reindex(periods).values
X[:, 2] = ff["smb"].reindex(periods).values
X[:, 3] = ff["hml"].reindex(periods).values
X[:, 4] = dt["def_"].reindex(periods).values
X[:, 5] = dt["term"].reindex(periods).values
X[:, 6] = vchg.reindex(periods).values
X[:, 7] = vlag.reindex(periods).values
xvalid = np.isfinite(X).all(axis=1)
X0 = np.where(xvalid[:, None], X, 0.0)
P = (X0[:, :, None] * X0[:, None, :]).reshape(T, 64)

# ---------- return grid ----------
codes, uniq = pd.factorize(p["cusip"])
N = len(uniq)
ti = to_idx(p["per"].values)
Y = np.full((T, N), np.nan)
Y[ti, codes] = p["ret_vw"].values

value = np.full(len(p), np.nan)
order = np.argsort(ti, kind="stable")
ti_sorted = ti[order]
bounds = np.searchsorted(ti_sorted, np.arange(T + 1))

for t in range(T):
    ridx = order[bounds[t]:bounds[t + 1]]
    if len(ridx) == 0:
        continue
    lo = max(0, t - W + 1)
    bonds = codes[ridx]
    Yw = Y[lo:t + 1][:, bonds]
    M = np.isfinite(Yw) & xvalid[lo:t + 1, None]
    cnt = M.sum(axis=0)
    ok = cnt >= MINOBS
    if not ok.any():
        continue
    Mf = M[:, ok].astype(np.float64)
    Yz = np.where(M[:, ok], Yw[:, ok], 0.0)
    A = (Mf.T @ P[lo:t + 1]).reshape(-1, 8, 8)
    b = Yz.T @ X0[lo:t + 1]
    Ainv = np.linalg.pinv(A)
    beta = np.einsum("nij,nj->ni", Ainv, b)
    value[ridx[ok]] = beta[:, 6] + beta[:, 7]

out = pd.DataFrame({"cusip": p["cusip"].astype(str), "date": p["date"],
                    "value": value.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
