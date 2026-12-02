import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- panel ----------
p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).dt.to_period("M")
p["ret_vw"] = p["ret_vw"].astype("float64")
p = p.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# ---------- factors ----------
rows = []
with open(IN + "ff_factors.csv", "r") as f:
    lines = f.read().splitlines()
started = False
for ln in lines:
    parts = [x.strip() for x in ln.split(",")]
    if not started:
        if len(parts) >= 5 and parts[1] == "Mkt-RF":
            started = True
        continue
    if len(parts) < 5:
        break
    k = parts[0]
    if not (k.isdigit() and len(k) == 6):
        break
    try:
        rows.append([int(k)] + [float(x) for x in parts[1:5]])
    except ValueError:
        break
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml", "rf"])
ff["per"] = pd.PeriodIndex(pd.to_datetime(ff["ym"].astype(str), format="%Y%m"), freq="M")
ff = ff.set_index("per")[["mkt", "smb", "hml"]] / 100.0

dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "def_", "term"])
dt["per"] = pd.to_datetime(dt["date"]).dt.to_period("M")
dt = dt.drop_duplicates("per", keep="last").set_index("per")[["def_", "term"]]

vx = pd.read_csv(IN + "vix_history.csv")
vx["d"] = pd.to_datetime(vx["DATE"], format="%m/%d/%Y")
vx = vx.sort_values("d")
vx["per"] = vx["d"].dt.to_period("M")
vm = vx.groupby("per")["CLOSE"].last()

allper = pd.period_range(min(p["date"].min(), ff.index.min(), vm.index.min()),
                         max(p["date"].max(), ff.index.max(), vm.index.max()), freq="M")
vm = vm.reindex(allper)
dvix = vm.diff()           # NaN if previous calendar month missing
dvix_l = dvix.shift(1)     # calendar-month lag

R = pd.DataFrame(index=allper)
R["mkt"] = ff["mkt"].reindex(allper)
R["smb"] = ff["smb"].reindex(allper)
R["hml"] = ff["hml"].reindex(allper)
R["def_"] = dt["def_"].reindex(allper)
R["term"] = dt["term"].reindex(allper)
R["vix"] = dvix
R["vixl"] = dvix_l
Xreg = R.values.astype(float)
T = len(allper)
valid_x = ~np.isnan(Xreg).any(axis=1)
X = np.column_stack([np.ones(T), np.where(np.isnan(Xreg), 0.0, Xreg)])
K = X.shape[1]
pos = {per: i for i, per in enumerate(allper)}

# ---------- return matrix ----------
cus, cidx = np.unique(p["cusip"].values, return_inverse=True)
tidx = p["date"].map(pos).values.astype(int)
nb = len(cus)
Y = np.full((nb, T), np.nan)
Y[cidx, tidx] = p["ret_vw"].values
Mfull = (~np.isnan(Y)) & valid_x[None, :]
Y0 = np.where(Mfull, Y, 0.0)

XX = np.einsum("ti,tj->tij", X, X).reshape(T, K * K)

W, MINOBS = 60, 12
out = np.full((nb, T), np.nan)
months_needed = np.unique(tidx)
for t in months_needed:
    lo = max(0, t - W + 1)
    M = Mfull[:, lo:t + 1].astype(float)
    n = M.sum(axis=1)
    sel = np.where((n >= MINOBS) & Mfull[:, t] | ((n >= MINOBS) & ~np.isnan(Y[:, t])))[0]
    if len(sel) == 0:
        continue
    Ms = M[sel]
    A = (Ms @ XX[lo:t + 1]).reshape(len(sel), K, K)
    B = (Y0[sel, lo:t + 1] @ X[lo:t + 1])
    try:
        beta = np.linalg.solve(A, B[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        beta = np.einsum("bij,bj->bi", np.linalg.pinv(A, rcond=1e-10), B)
    # guard against near-singular fits
    bad = ~np.isfinite(beta).all(axis=1)
    res = beta[:, 6] + beta[:, 7]
    res[bad] = np.nan
    out[sel, t] = res

val = out[cidx, tidx]
res = pd.DataFrame({"cusip": p["cusip"].values,
                    "date": p["date"].dt.to_timestamp("M").values.astype("datetime64[ns]"),
                    "value": val.astype("float64")})
# calendar month end
res["date"] = (p["date"].dt.to_timestamp() + pd.offsets.MonthEnd(0)).values.astype("datetime64[ns]")
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
