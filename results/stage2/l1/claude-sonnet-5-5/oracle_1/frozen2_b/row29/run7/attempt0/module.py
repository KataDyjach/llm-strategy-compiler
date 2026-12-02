import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------------- panel ----------------
p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["m"] = p["date"].dt.year * 12 + (p["date"].dt.month - 1)
p["ret_vw"] = p["ret_vw"].astype("float64")
p = p.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

mmin, mmax = int(p["m"].min()), int(p["m"].max())
lo = mmin - 59
months = np.arange(lo, mmax + 1)
T = len(months)


def mi(dt):
    d = pd.to_datetime(dt)
    return (d.dt.year * 12 + (d.dt.month - 1)).values


# ---------------- Fama-French ----------------
rows = []
with open(IN + "ff_factors.csv", "r", errors="ignore") as f:
    for line in f:
        parts = [x.strip() for x in line.strip().split(",")]
        if len(parts) >= 4 and parts[0].isdigit() and len(parts[0]) == 6:
            try:
                rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                pass
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml"])
ff["m"] = (ff["ym"] // 100) * 12 + (ff["ym"] % 100 - 1)
for c in ["mkt", "smb", "hml"]:
    ff[c] = ff[c] / 100.0
ff = ff.drop_duplicates("m").set_index("m")

# ---------------- DEF / TERM ----------------
dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "term", "def_"])
dt["m"] = mi(dt["date"])
dt = dt.drop_duplicates("m", keep="last").set_index("m")

# ---------------- VIX ----------------
v = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
v["DATE"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
v = v.dropna(subset=["CLOSE"]).sort_values("DATE")
v["m"] = v["DATE"].dt.year * 12 + (v["DATE"].dt.month - 1)
vm = v.groupby("m")["CLOSE"].last()
full = pd.RangeIndex(int(vm.index.min()), int(vm.index.max()) + 1)
vm = vm.reindex(full)
dv = (vm - vm.shift(1)) / 100.0
dvl = dv.shift(1)

reg = pd.DataFrame(index=months)
reg["const"] = 1.0
reg["mkt"] = ff["mkt"].reindex(months)
reg["smb"] = ff["smb"].reindex(months)
reg["hml"] = ff["hml"].reindex(months)
reg["def"] = dt["def_"].reindex(months)
reg["term"] = dt["term"].reindex(months)
reg["vix"] = dv.reindex(months)
reg["vixl"] = dvl.reindex(months)
X = reg.values.astype("float64")  # T x 8
Xok = ~np.isnan(X).any(axis=1)

# ---------------- return matrix ----------------
codes, uniq = pd.factorize(p["cusip"])
nb = len(uniq)
R = np.full((nb, T), np.nan)
R[codes, p["m"].values - lo] = p["ret_vw"].values

# ---------------- rolling regressions ----------------
out_c, out_d, out_v = [], [], []
p["code"] = codes
groups = p.groupby("m")
for t_abs, g in groups:
    t = t_abs - lo
    s = max(0, t - 59)
    Xw = X[s:t + 1]
    okw = Xok[s:t + 1]
    if okw.sum() < 12:
        continue
    Xw = np.where(okw[:, None], Xw, 0.0)
    b = g["code"].values
    Rw = R[b, s:t + 1]
    M = (~np.isnan(Rw)) & okw[None, :]
    n = M.sum(axis=1)
    keep = n >= 12
    if not keep.any():
        continue
    bk = b[keep]
    Mk = M[keep].astype("float64")
    Rk = np.where(M[keep], Rw[keep], 0.0)
    A = Mk[:, :, None] * Xw[None, :, :]
    XtX = np.matmul(A.transpose(0, 2, 1), Xw)
    Xty = np.einsum("bw,wi->bi", Rk, Xw)
    beta = np.einsum("bij,bj->bi", np.linalg.pinv(XtX), Xty)
    val = beta[:, 6] + beta[:, 7]
    out_c.append(uniq[bk])
    out_d.append(np.full(len(bk), t_abs))
    out_v.append(val)

if out_c:
    c = np.concatenate(out_c)
    d = np.concatenate(out_d)
    vv = np.concatenate(out_v)
else:
    c = np.array([], dtype=object)
    d = np.array([], dtype=int)
    vv = np.array([], dtype=float)

yrs = d // 12
mons = d % 12 + 1
dates = pd.to_datetime(pd.DataFrame({"year": yrs, "month": mons, "day": 1})) + pd.offsets.MonthEnd(0)
res = pd.DataFrame({
    "cusip": pd.Series(c, dtype=object).astype(str),
    "date": dates.values.astype("datetime64[ns]"),
    "value": vv.astype("float64"),
})
res.loc[~np.isfinite(res["value"]), "value"] = np.nan

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
