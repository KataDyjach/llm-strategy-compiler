import numpy as np
import pandas as pd

# ---------- load ----------
panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["ret_vw"] = panel["ret_vw"].astype("float64")
panel["per"] = pd.to_datetime(panel["date"]).dt.to_period("M")
panel = panel.drop_duplicates(["cusip", "per"], keep="last").reset_index(drop=True)

# Fama-French monthly
rows = []
with open("/inputs/ff_factors.csv") as f:
    lines = f.read().splitlines()
for ln in lines[5:]:
    parts = [p.strip() for p in ln.split(",")]
    if len(parts) >= 5 and parts[0].isdigit() and len(parts[0]) == 6:
        try:
            rows.append((pd.Period(parts[0][:4] + "-" + parts[0][4:], "M"),
                         float(parts[1]) / 100, float(parts[2]) / 100, float(parts[3]) / 100))
        except ValueError:
            pass
    elif parts[0].startswith("Annual"):
        break
ff = pd.DataFrame(rows, columns=["per", "mkt", "smb", "hml"]).set_index("per")

# DEF/TERM
dt = pd.read_parquet("/inputs/supplied_def_term.parquet", columns=["date", "term", "def_"])
dt["per"] = pd.to_datetime(dt["date"]).dt.to_period("M")
dt = dt.drop_duplicates("per", keep="last").set_index("per")[["def_", "term"]]

# VIX: month-end close, monthly change in points
vx = pd.read_csv("/inputs/vix_history.csv", usecols=["DATE", "CLOSE"])
vx["DATE"] = pd.to_datetime(vx["DATE"], format="%m/%d/%Y")
vx = vx.sort_values("DATE")
vx["per"] = vx["DATE"].dt.to_period("M")
vm = vx.groupby("per")["CLOSE"].last()
full = pd.period_range(vm.index.min(), vm.index.max(), freq="M")
vm = vm.reindex(full)
dvix = vm.diff()
dvix.name = "dvix"

# ---------- month grid ----------
pers = pd.period_range(panel["per"].min(), panel["per"].max(), freq="M")
T = len(pers)
reg = pd.DataFrame(index=pers)
reg = reg.join(ff[["mkt", "smb", "hml"]]).join(dt[["def_", "term"]])
reg["vix"] = dvix.reindex(pers)
reg["vixlag"] = dvix.reindex(pers - 1).values
cols = ["mkt", "smb", "hml", "def_", "term", "vix", "vixlag"]
R = reg[cols].to_numpy(dtype=float)
valid_row = np.isfinite(R).all(axis=1)
sd = np.nanstd(R[valid_row], axis=0) if valid_row.any() else np.ones(7)
sd[~np.isfinite(sd) | (sd == 0)] = 1.0
Rs = np.where(valid_row[:, None], R / sd, 0.0)
X = np.hstack([np.ones((T, 1)), Rs])  # T x 8

# ---------- bond x month matrices ----------
codes, uniq = pd.factorize(panel["cusip"])
tidx = pers.get_indexer(panel["per"])
B = len(uniq)
Y = np.full((B, T), np.nan)
Y[codes, tidx] = panel["ret_vw"].to_numpy()
present = np.zeros((B, T), dtype=bool)
present[codes, tidx] = True

out = np.full((B, T), np.nan)
for k in range(T):
    s = max(0, k - 59)
    v = valid_row[s:k + 1]
    if v.sum() < 12:
        continue
    Yw = Y[:, s:k + 1]
    M = np.isfinite(Yw) & v[None, :]
    n = M.sum(1)
    sel = np.where(present[:, k] & (n >= 12))[0]
    if len(sel) == 0:
        continue
    Xw = X[s:k + 1] * v[:, None]
    XX = (Xw[:, :, None] * Xw[:, None, :]).reshape(len(Xw), 64)
    Ms = M[sel].astype(float)
    A = (Ms @ XX).reshape(len(sel), 8, 8)
    Y0 = np.where(M[sel], Yw[sel], 0.0)
    b = Y0 @ Xw
    coef = np.einsum("bij,bj->bi", np.linalg.pinv(A, rcond=1e-10, hermitian=True), b)
    out[sel, k] = coef[:, 6] / sd[5] + coef[:, 7] / sd[6]

vals = out[codes, tidx]
res = pd.DataFrame({
    "cusip": panel["cusip"].astype(str).to_numpy(),
    "date": panel["per"].dt.to_timestamp("M").astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
