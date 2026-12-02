import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- panel ----------
p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ret_vw"] = p["ret_vw"].astype("float64")
p = p.drop_duplicates(["cusip", "date"], keep="last")
p["date"] = p["date"] + pd.offsets.MonthEnd(0)

# ---------- Fama-French ----------
rows = []
with open(IN + "ff_factors.csv") as f:
    lines = f.read().splitlines()
for ln in lines[5:]:
    parts = [x.strip() for x in ln.split(",")]
    if len(parts) >= 4 and parts[0].isdigit() and len(parts[0]) == 6:
        rows.append([int(parts[0])] + [float(x) for x in parts[1:4]])
    elif rows:
        break
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml"])
ff["date"] = pd.to_datetime(ff["ym"].astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
for c in ["mkt", "smb", "hml"]:
    ff[c] = ff[c] / 100.0
ff = ff[["date", "mkt", "smb", "hml"]]

# ---------- DEF / TERM ----------
dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "term", "def_"])
dt["date"] = pd.to_datetime(dt["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
dt = dt.drop_duplicates("date", keep="last")

# ---------- VIX ----------
v = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
v["DATE"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
v = v.dropna(subset=["CLOSE"]).sort_values("DATE")
v["me"] = v["DATE"] + pd.offsets.MonthEnd(0)
vm = v.groupby("me")["CLOSE"].last()
full = pd.date_range(vm.index.min(), vm.index.max(), freq="ME")
vm = vm.reindex(full)
vix = (vm - vm.shift(1)) / 100.0
vixlag = vix.shift(1)
vdf = pd.DataFrame({"date": full, "vix": vix.values, "vixlag": vixlag.values})

fac = ff.merge(dt, on="date", how="outer").merge(vdf, on="date", how="outer")
fac = fac[["date", "mkt", "smb", "hml", "def_", "term", "vix", "vixlag"]]

p = p.merge(fac, on="date", how="left")
p["m"] = p["date"].dt.year * 12 + p["date"].dt.month
p = p.sort_values(["cusip", "m"]).reset_index(drop=True)

xcols = ["mkt", "smb", "hml", "def_", "term", "vix", "vixlag"]
X = np.ones((len(p), 8))
X[:, 1:] = p[xcols].to_numpy(dtype="float64")
y = p["ret_vw"].to_numpy()
valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
X = np.where(valid[:, None], X, 0.0)
y = np.where(valid, y, 0.0)

iu, ju = np.triu_indices(8)
nf = len(iu) + 8 + 1
F = np.empty((len(p), nf))
F[:, :len(iu)] = X[:, iu] * X[:, ju]
F[:, len(iu):len(iu) + 8] = X * y[:, None]
F[:, -1] = valid.astype(float)
del X

codes, uniq = pd.factorize(p["cusip"].to_numpy())
m = p["m"].to_numpy()
bounds = np.flatnonzero(np.diff(codes)) + 1
starts = np.r_[0, bounds]
ends = np.r_[bounds, len(p)]

S = np.empty_like(F)
for s, e in zip(starts, ends):
    cs = np.zeros((e - s + 1, nf))
    np.cumsum(F[s:e], axis=0, out=cs[1:])
    ms = m[s:e]
    st = np.searchsorted(ms, ms - 59, side="left")
    S[s:e] = cs[1:] - cs[st]
del F

cnt = S[:, -1]
ok = np.flatnonzero(cnt >= 12)
val = np.full(len(p), np.nan)
nu = len(iu)
B = 100000
for i in range(0, len(ok), B):
    idx = ok[i:i + B]
    A = np.empty((len(idx), 8, 8))
    A[:, iu, ju] = S[idx, :nu]
    A[:, ju, iu] = S[idx, :nu]
    b = S[idx, nu:nu + 8]
    Ap = np.linalg.pinv(A)
    beta = np.einsum("nij,nj->ni", Ap, b)
    val[idx] = beta[:, 6] + beta[:, 7]

out = pd.DataFrame({"cusip": p["cusip"].astype(str),
                    "date": p["date"].astype("datetime64[ns]"),
                    "value": val.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
