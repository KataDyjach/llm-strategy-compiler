import re
import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

def midx(dt):
    dt = pd.DatetimeIndex(dt)
    return (dt.year * 12 + dt.month - 1).to_numpy().astype(np.int64)

# ---------------- panel ----------------
p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ret_vw"] = p["ret_vw"].astype("float64")
p.loc[~np.isfinite(p["ret_vw"].to_numpy()), "ret_vw"] = np.nan
p = p.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)
p["m"] = midx(p["date"])
m0, m1 = int(p["m"].min()), int(p["m"].max())
M = m1 - m0 + 1
months = np.arange(m0, m1 + 1)

# ---------------- Fama-French ----------------
ff = {}
with open(IN + "ff_factors.csv", "r") as f:
    started = False
    for line in f:
        s = line.strip()
        if s.startswith("Annual"):
            break
        parts = [x.strip() for x in s.split(",")]
        if len(parts) >= 4 and re.fullmatch(r"\d{6}", parts[0]):
            try:
                ff[int(parts[0])] = [float(parts[1]) / 100, float(parts[2]) / 100, float(parts[3]) / 100]
            except ValueError:
                pass
ffm = np.full((M, 3), np.nan)
for k, v in ff.items():
    mi = (k // 100) * 12 + (k % 100) - 1
    if m0 <= mi <= m1:
        ffm[mi - m0] = v

# ---------------- DEF / TERM ----------------
dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "term", "def_"])
dti = midx(pd.to_datetime(dt["date"]))
dtm = np.full((M, 2), np.nan)
for mi, d, t in zip(dti, dt["def_"].to_numpy(float), dt["term"].to_numpy(float)):
    if m0 <= mi <= m1:
        dtm[mi - m0] = [d, t]

# ---------------- VIX ----------------
v = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
v["DATE"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
v = v.dropna(subset=["CLOSE"]).sort_values("DATE")
v["m"] = midx(v["DATE"])
vc = v.groupby("m")["CLOSE"].last()
full = pd.Series(np.nan, index=np.arange(min(m0, int(vc.index.min())) - 2, m1 + 1))
full.loc[vc.index.intersection(full.index)] = vc.loc[vc.index.intersection(full.index)]
vreg = (full - full.shift(1)) / 100.0
vlag = vreg.shift(1)
vcur = vreg.reindex(months).to_numpy()
vlg = vlag.reindex(months).to_numpy()

# ---------------- design ----------------
X = np.column_stack([np.ones(M), ffm, dtm, vcur, vlg])  # 8 cols
K = X.shape[1]
valid = np.isfinite(X).all(axis=1)
Xz = np.where(valid[:, None], X, 0.0)

# ---------------- bond x month matrices ----------------
codes, uniq = pd.factorize(p["cusip"])
B = len(uniq)
bi = codes.astype(np.int64)
mi_ = (p["m"].to_numpy() - m0).astype(np.int64)
Y = np.zeros((B, M))
OBS = np.zeros((B, M))
y = p["ret_vw"].to_numpy()
ok = np.isfinite(y)
Y[bi[ok], mi_[ok]] = y[ok]
OBS[bi[ok], mi_[ok]] = 1.0
OBS *= valid[None, :].astype(float)

# band window matrix: month m contributes to t if t-59 <= m <= t
idx = np.arange(M)
W = ((idx[:, None] <= idx[None, :]) & (idx[:, None] >= idx[None, :] - 59)).astype(float)

N = len(p)
n_obs = (OBS @ W)[bi, mi_]
G = np.zeros((N, K, K))
H = np.zeros((N, K))
for i in range(K):
    for j in range(i, K):
        s = (OBS * (Xz[:, i] * Xz[:, j])[None, :]) @ W
        g = s[bi, mi_]
        G[:, i, j] = g
        G[:, j, i] = g
    s = (OBS * Y * Xz[:, i][None, :]) @ W
    H[:, i] = s[bi, mi_]
del OBS, Y

value = np.full(N, np.nan)
sel = np.where(n_obs >= 12)[0]
CH = 100000
for a in range(0, len(sel), CH):
    ii = sel[a:a + CH]
    try:
        P = np.linalg.pinv(G[ii], rcond=1e-10, hermitian=True)
    except Exception:
        P = np.linalg.pinv(G[ii], rcond=1e-10)
    beta = np.einsum("nij,nj->ni", P, H[ii])
    value[ii] = beta[:, 6] + beta[:, 7]
value[~np.isfinite(value)] = np.nan

res = pd.DataFrame({"cusip": p["cusip"].astype(str).to_numpy(),
                    "date": p["date"].to_numpy().astype("datetime64[ns]"),
                    "value": value.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet(OUT, index=False)
