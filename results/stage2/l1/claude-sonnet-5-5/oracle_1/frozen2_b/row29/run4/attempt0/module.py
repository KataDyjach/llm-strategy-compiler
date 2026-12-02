import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- Fama-French monthly ----------
rows = []
with open(IN + "ff_factors.csv") as f:
    lines = f.read().splitlines()
started = False
for ln in lines[4:]:
    parts = [p.strip() for p in ln.split(",")]
    if not started:
        started = True  # header line
        continue
    if len(parts) < 4 or not (parts[0].isdigit() and len(parts[0]) == 6):
        break
    rows.append([int(parts[0])] + [float(x) for x in parts[1:4]])
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml"])
ff["midx"] = (ff.ym // 100) * 12 + (ff.ym % 100) - 1
for c in ["mkt", "smb", "hml"]:
    ff[c] = ff[c] / 100.0
ff = ff.drop_duplicates("midx").set_index("midx")[["mkt", "smb", "hml"]]

# ---------- DEF / TERM ----------
dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "term", "def_"])
dt["date"] = pd.to_datetime(dt["date"])
dt["midx"] = dt.date.dt.year * 12 + dt.date.dt.month - 1
dt = dt.drop_duplicates("midx", keep="last").set_index("midx")[["def_", "term"]]

# ---------- VIX ----------
vx = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
vx["d"] = pd.to_datetime(vx["DATE"], format="%m/%d/%Y")
vx = vx.dropna(subset=["CLOSE"]).sort_values("d")
vx["midx"] = vx.d.dt.year * 12 + vx.d.dt.month - 1
vm = vx.groupby("midx")["CLOSE"].last()
full = np.arange(vm.index.min(), vm.index.max() + 1)
vm = vm.reindex(full)
dv = (vm - vm.shift(1)) / 100.0
dvl = dv.shift(1)
vixdf = pd.DataFrame({"vix": dv, "vixlag": dvl})

reg = ff.join(dt, how="outer").join(vixdf, how="outer").sort_index()
reg = reg[["mkt", "smb", "hml", "def_", "term", "vix", "vixlag"]]

# ---------- Panel ----------
p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["midx"] = p.date.dt.year * 12 + p.date.dt.month - 1
p = p.drop_duplicates(["cusip", "midx"], keep="last")
p["cid"] = pd.factorize(p["cusip"])[0]
p = p.sort_values(["cid", "midx"]).reset_index(drop=True)
N = len(p)
m0 = int(p.midx.min())
midx = p.midx.values
key = p.cid.values.astype(np.int64) * 1000 + (midx - m0)
start = np.searchsorted(key, key - 59, side="left")
end = np.arange(N) + 1

R = reg.reindex(midx)
X = np.column_stack([np.ones(N)] + [R[c].values.astype(np.float64) for c in reg.columns])
y = p.ret_vw.values.astype(np.float64)
Z = np.column_stack([X, y])
ok = np.isfinite(Z).all(axis=1)
Z = np.where(ok[:, None], Z, 0.0)

cnt_c = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
nobs = cnt_c[end] - cnt_c[start]

k = 8
pairs = [(i, j) for i in range(k + 1) for j in range(i, k + 1)]
S = np.empty((N, len(pairs)), dtype=np.float64)
for t, (i, j) in enumerate(pairs):
    c = np.concatenate([[0.0], np.cumsum(Z[:, i] * Z[:, j])])
    S[:, t] = c[end] - c[start]
    del c

valid = np.where(nobs >= 12)[0]
value = np.full(N, np.nan)
pidx = {pr: t for t, pr in enumerate(pairs)}
chunk = 200000
for s in range(0, len(valid), chunk):
    ids = valid[s:s + chunk]
    A = np.empty((len(ids), k, k))
    b = np.empty((len(ids), k))
    for i in range(k):
        for j in range(i, k):
            v = S[ids, pidx[(i, j)]]
            A[:, i, j] = v
            A[:, j, i] = v
        b[:, i] = S[ids, pidx[(i, k)]]
    try:
        P = np.linalg.pinv(A, hermitian=True)
    except Exception:
        P = np.linalg.pinv(A)
    beta = np.einsum("nij,nj->ni", P, b)
    value[ids] = beta[:, 6] + beta[:, 7]  # indices: 0 const,1-5 factors,6 vix,7 vixlag

out = pd.DataFrame({"cusip": p.cusip.values, "date": p.date.values, "value": value.astype(np.float64)})
out.loc[~np.isfinite(out.value), "value"] = np.nan
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
