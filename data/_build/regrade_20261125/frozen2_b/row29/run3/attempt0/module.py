import numpy as np
import pandas as pd

# ---------- panel ----------
p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ret_vw"] = p["ret_vw"].astype("float64")
p["m"] = p["date"].dt.year * 12 + (p["date"].dt.month - 1)
p = p.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

m0, m1 = int(p["m"].min()), int(p["m"].max())
nm = m1 - m0 + 1
months = np.arange(m0, m1 + 1)

# ---------- Fama-French ----------
rows = []
started = False
with open("/inputs/ff_factors.csv") as f:
    for line in f:
        parts = [x.strip() for x in line.strip().split(",")]
        if len(parts) >= 4 and parts[0].isdigit() and len(parts[0]) == 6:
            started = True
            try:
                rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                pass
        elif started:
            break
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml"])
ff["m"] = (ff["ym"] // 100) * 12 + (ff["ym"] % 100 - 1)
for c in ["mkt", "smb", "hml"]:
    ff[c] = ff[c] / 100.0
ff = ff.drop_duplicates("m", keep="last").set_index("m")[["mkt", "smb", "hml"]]

# ---------- DEF / TERM ----------
dt = pd.read_parquet("/inputs/supplied_def_term.parquet", columns=["date", "term", "def_"])
dt["date"] = pd.to_datetime(dt["date"])
dt["m"] = dt["date"].dt.year * 12 + (dt["date"].dt.month - 1)
dt = dt.drop_duplicates("m", keep="last").set_index("m")[["def_", "term"]]

# ---------- VIX ----------
v = pd.read_csv("/inputs/vix_history.csv", usecols=["DATE", "CLOSE"])
v["d"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
v = v.dropna(subset=["CLOSE"]).sort_values("d")
v["m"] = v["d"].dt.year * 12 + (v["d"].dt.month - 1)
vm = v.groupby("m")["CLOSE"].last()
full = np.arange(min(int(vm.index.min()), m0 - 2), max(int(vm.index.max()), m1) + 1)
vm = vm.reindex(full)
dv = (vm - vm.shift(1)) / 100.0
dvl = dv.shift(1)

reg = pd.DataFrame(index=months)
reg["const"] = 1.0
reg["mkt"] = ff["mkt"].reindex(months).values
reg["smb"] = ff["smb"].reindex(months).values
reg["hml"] = ff["hml"].reindex(months).values
reg["def_"] = dt["def_"].reindex(months).values
reg["term"] = dt["term"].reindex(months).values
reg["vix"] = dv.reindex(months).values
reg["vixl"] = dvl.reindex(months).values
X = reg.values.astype(float)
valid = np.isfinite(X).all(axis=1)
Xz = np.where(valid[:, None], X, 0.0)

# ---------- bond x month matrix ----------
codes, uniq = pd.factorize(p["cusip"])
nb = len(uniq)
mi = (p["m"].values - m0).astype(int)
R = np.full((nb, nm), np.nan)
R[codes, mi] = p["ret_vw"].values
P = np.zeros((nb, nm), dtype=bool)
P[codes, mi] = True

value = np.full(len(p), np.nan)
# map from (bond, month) to row index
rowidx = np.full((nb, nm), -1, dtype=np.int64)
rowidx[codes, mi] = np.arange(len(p))

W = 60
for t in range(nm):
    lo = max(0, t - W + 1)
    vw = valid[lo:t + 1]
    if vw.sum() < 12:
        continue
    Rm = R[:, lo:t + 1]
    M = np.isfinite(Rm) & vw[None, :]
    cnt = M.sum(1)
    sel = np.where(P[:, t] & (cnt >= 12))[0]
    if len(sel) == 0:
        continue
    Xw = Xz[lo:t + 1]
    outer = (Xw[:, :, None] * Xw[:, None, :]).reshape(len(Xw), -1)
    Ms = M[sel].astype(float)
    XtX = (Ms @ outer).reshape(len(sel), 8, 8)
    Rz = np.where(M[sel], Rm[sel], 0.0)
    Xty = Rz @ Xw
    beta = np.einsum("nij,nj->ni", np.linalg.pinv(XtX), Xty)
    value[rowidx[sel, t]] = beta[:, 6] + beta[:, 7]

out = pd.DataFrame({
    "cusip": p["cusip"].astype(str).values,
    "date": p["date"].values.astype("datetime64[ns]"),
    "value": value.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
