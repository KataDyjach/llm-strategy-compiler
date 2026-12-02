import numpy as np
import pandas as pd

IN = "/inputs/"

def month_end(s):
    return (pd.to_datetime(s).dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")

def read_ff():
    rows = []
    with open(IN + "ff_factors.csv") as f:
        lines = f.read().splitlines()
    started = False
    for ln in lines:
        if not started:
            if "Mkt-RF" in ln:
                started = True
            continue
        if ln.strip().startswith("Annual"):
            break
        p = [x.strip() for x in ln.split(",")]
        if len(p) < 5 or not p[0].isdigit() or len(p[0]) != 6:
            continue
        try:
            rows.append([int(p[0])] + [float(x) for x in p[1:5]])
        except ValueError:
            continue
    ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml", "rf"])
    ff["date"] = (pd.to_datetime(ff["ym"].astype(str) + "01", format="%Y%m%d")
                  .dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    for c in ["mkt", "smb", "hml"]:
        ff[c] = ff[c] / 100.0
    return ff[["date", "mkt", "smb", "hml"]].set_index("date")

def main():
    pan = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
    pan["cusip"] = pan["cusip"].astype(object).astype(str).str.strip().str.upper()
    pan["date"] = pd.to_datetime(pan["date"]).astype("datetime64[ns]")
    pan["ret_vw"] = pan["ret_vw"].astype("float64")
    pan = pan.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

    months = pd.date_range(pan["date"].min(), pan["date"].max(), freq="ME").astype("datetime64[ns]")
    T = len(months)

    ff = read_ff()
    dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "term", "def_"])
    dt["date"] = pd.to_datetime(dt["date"]).astype("datetime64[ns]")
    dt = dt.drop_duplicates("date").set_index("date")

    vx = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
    vx["DATE"] = pd.to_datetime(vx["DATE"], format="%m/%d/%Y")
    vx = vx.dropna().sort_values("DATE")
    vx["m"] = vx["DATE"].dt.to_period("M").dt.to_timestamp("M").astype("datetime64[ns]")
    vm = vx.groupby("m")["CLOSE"].last()
    full = pd.date_range(min(vm.index.min(), months.min() - pd.offsets.MonthEnd(1)),
                         max(vm.index.max(), months.max()), freq="ME").astype("datetime64[ns]")
    vm = vm.reindex(full)
    dv = vm.diff()  # change vs previous calendar month-end (NaN if missing)

    reg = pd.DataFrame(index=months)
    reg["mkt"] = ff["mkt"].reindex(months)
    reg["smb"] = ff["smb"].reindex(months)
    reg["hml"] = ff["hml"].reindex(months)
    reg["def"] = dt["def_"].reindex(months)
    reg["term"] = dt["term"].reindex(months)
    reg["dvix"] = dv.reindex(months)
    reg["dvix_l"] = dv.shift(1).reindex(months)
    Xr = reg.values.astype(float)
    k = Xr.shape[1] + 1
    X = np.column_stack([np.ones(T), Xr])
    xok = ~np.isnan(X).any(axis=1)
    X0 = np.where(xok[:, None], X, 0.0)

    cus, cinv = np.unique(pan["cusip"].values, return_inverse=True)
    N = len(cus)
    tidx = months.get_indexer(pan["date"])
    R = np.full((N, T), np.nan)
    R[cinv, tidx] = pan["ret_vw"].values
    M = (~np.isnan(R)) & xok[None, :]
    R0 = np.where(M, R, 0.0)
    Mf = M.astype(float)

    XX = (X0[:, :, None] * X0[:, None, :]).reshape(T, k * k)
    BETA = np.full((N, T), np.nan)

    for t in range(T):
        lo = max(0, t - 59)
        Mw = Mf[:, lo:t + 1]
        n = Mw.sum(axis=1)
        ok = (n >= 12) & (~np.isnan(R[:, t]) | True)
        idx = np.where(ok)[0]
        if len(idx) == 0:
            continue
        A = (Mw[idx] @ XX[lo:t + 1]).reshape(-1, k, k)
        b = (R0[idx, lo:t + 1] * Mw[idx]) @ X0[lo:t + 1]
        try:
            sol = np.linalg.solve(A, b[..., None])[..., 0]
        except np.linalg.LinAlgError:
            sol = np.full((len(idx), k), np.nan)
            for j in range(len(idx)):
                try:
                    sol[j] = np.linalg.solve(A[j], b[j])
                except np.linalg.LinAlgError:
                    sol[j] = np.linalg.pinv(A[j]) @ b[j]
        # rank check: flag near-singular systems
        try:
            rc = np.linalg.cond(A)
            sol[rc > 1e12] = np.nan
        except Exception:
            pass
        BETA[idx, t] = sol[:, -2] + sol[:, -1]

    val = BETA[cinv, tidx]
    out = pd.DataFrame({"cusip": pan["cusip"].astype(str).values,
                        "date": pan["date"].values.astype("datetime64[ns]"),
                        "value": val.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)

main()
