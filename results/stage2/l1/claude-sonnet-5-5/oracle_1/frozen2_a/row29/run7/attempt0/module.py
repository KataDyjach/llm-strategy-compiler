import numpy as np
import pandas as pd

def mnum(dt):
    return (dt.dt.year * 12 + dt.dt.month - 1).astype(int)

# ---------- panel ----------
p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["ret_vw"] = p["ret_vw"].astype("float64")
p["m"] = mnum(p["date"])
p = p.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

# ---------- factors ----------
rows = []
with open("/inputs/ff_factors.csv", "r") as f:
    lines = f.read().splitlines()
for ln in lines[4:]:
    s = ln.strip()
    if s.startswith("Annual"):
        break
    parts = [x.strip() for x in s.split(",")]
    if len(parts) >= 5 and parts[0].isdigit() and len(parts[0]) == 6:
        try:
            rows.append([int(parts[0])] + [float(x) for x in parts[1:5]])
        except ValueError:
            pass
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml", "rf"])
ff["m"] = (ff["ym"] // 100) * 12 + ff["ym"] % 100 - 1
for c in ["mkt", "smb", "hml"]:
    ff[c] = ff[c] / 100.0
ff = ff.set_index("m")[["mkt", "smb", "hml"]]

dt_ = pd.read_parquet("/inputs/supplied_def_term.parquet", columns=["date", "term", "def_"])
dt_["m"] = mnum(pd.to_datetime(dt_["date"]))
dt_ = dt_.drop_duplicates("m", keep="last").set_index("m")[["def_", "term"]]

# ---------- VIX: monthly change in month-end close ----------
v = pd.read_csv("/inputs/vix_history.csv", usecols=["DATE", "CLOSE"])
v["d"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
v = v.sort_values("d")
v["m"] = v["d"].dt.year * 12 + v["d"].dt.month - 1
vm = v.groupby("m")["CLOSE"].last()
vm = vm.reindex(np.arange(vm.index.min(), vm.index.max() + 1))
dvix = vm.diff()

m0, m1 = int(p["m"].min()), int(p["m"].max())
grid = np.arange(m0 - 1, m1 + 1)
R = pd.DataFrame(index=grid)
R["mkt"] = ff["mkt"].reindex(grid)
R["smb"] = ff["smb"].reindex(grid)
R["hml"] = ff["hml"].reindex(grid)
R["def_"] = dt_["def_"].reindex(grid)
R["term"] = dt_["term"].reindex(grid)
R["vix"] = dvix.reindex(grid)
R["vixl"] = dvix.reindex(grid - 1).values
R = R.loc[m0:m1]
months = R.index.values
T = len(months)
Xraw = R.values.astype(float)
valid = ~np.isnan(Xraw).any(axis=1)
mu = np.nanmean(Xraw[valid], axis=0)
sd = np.nanstd(Xraw[valid], axis=0)
sd[sd == 0] = 1.0
Z = (Xraw - mu) / sd
Z[~valid] = 0.0
X = np.concatenate([np.ones((T, 1)), Z], axis=1)  # T x 8
K = X.shape[1]
XX = (X[:, :, None] * X[:, None, :]).reshape(T, K * K)
iv, il = 6, 7  # indices in coefficient vector (const at 0): vix=6, vixl=7
sdv, sdl = sd[5], sd[6]

# ---------- matrices ----------
codes, uniq = pd.factorize(p["cusip"])
N = len(uniq)
ti = (p["m"].values - m0)
Y = np.full((N, T), np.nan)
Y[codes, ti] = p["ret_vw"].values
obs = ~np.isnan(Y)
Y0 = np.where(obs, Y, 0.0)

val = np.full(len(p), np.nan)
# map (code, t) -> row index
rowidx = np.full((N, T), -1, dtype=np.int64)
rowidx[codes, ti] = np.arange(len(p))

for t in range(T):
    s = max(0, t - 59)
    sel = np.where(obs[:, t])[0]
    if len(sel) == 0:
        continue
    M = (obs[sel, s:t + 1] & valid[s:t + 1][None, :]).astype(float)
    cnt = M.sum(axis=1)
    ok = cnt >= 12
    if not ok.any():
        continue
    sel = sel[ok]
    M = M[ok]
    A = (M @ XX[s:t + 1]).reshape(-1, K, K)
    b = (Y0[sel, s:t + 1] * M) @ X[s:t + 1]
    beta = np.einsum("nij,nj->ni", np.linalg.pinv(A, hermitian=True), b)
    res = beta[:, iv] / sdv + beta[:, il] / sdl
    val[rowidx[sel, t]] = res

out = pd.DataFrame({"cusip": p["cusip"].astype(str).values,
                    "date": pd.to_datetime(p["date"]).values.astype("datetime64[ns]"),
                    "value": val.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
