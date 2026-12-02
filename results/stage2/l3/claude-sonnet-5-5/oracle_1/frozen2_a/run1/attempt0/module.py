import os
import numpy as np
import pandas as pd

INP = "/inputs/prepared_panel.parquet"
OUT = "/output"
os.makedirs(OUT, exist_ok=True)

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
INSTR = CHARS + ["const"]
K = 5
L = 30

df = pd.read_parquet(INP, columns=["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"])
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.dropna(subset=CHARS + ["r_dts"]).reset_index(drop=True)
df = df.sort_values(["date", "cusip"], kind="mergesort").reset_index(drop=True)

dates = np.array(sorted(df["date"].unique()))
T_all = len(dates)
date_idx = pd.Series(np.arange(T_all), index=dates)
mid = df["date"].map(date_idx).values

Zall = np.column_stack([df[CHARS].values.astype(float), np.ones(len(df))])
yall = df["r_dts"].values.astype(float)

# month slices
bounds = np.searchsorted(mid, np.arange(T_all + 1))
Zs = [Zall[bounds[t]:bounds[t + 1]] for t in range(T_all)]
ys = [yall[bounds[t]:bounds[t + 1]] for t in range(T_all)]
G = np.stack([z.T @ z for z in Zs])            # (T,30,30)
B = np.stack([z.T @ y for z, y in zip(Zs, ys)])  # (T,30)


def solve_F(Gam, Gt, Bt):
    # f_s = (Gam' G_s Gam)^-1 Gam' b_s
    M = np.einsum("ik,sij,jl->skl", Gam, Gt, Gam)
    r = Bt @ Gam
    return np.linalg.solve(M, r[:, :, None])[:, :, 0]


def solve_Gam(F, Gt, Bt):
    T = F.shape[0]
    ff = (F[:, :, None] * F[:, None, :]).reshape(T, K * K)
    A = (ff.T @ Gt.reshape(T, L * L)).reshape(K, K, L, L)
    A = A.transpose(0, 2, 1, 3).reshape(K * L, K * L)
    rhs = (Bt.T @ F).ravel(order="F")
    try:
        v = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        v = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return v.reshape((L, K), order="F")


def normalize(Gam, F):
    Q, R = np.linalg.qr(Gam)
    F = F @ R.T
    Gam = Q
    S = F.T @ F / F.shape[0]
    w, V = np.linalg.eigh(S)
    order = np.argsort(-w)
    V = V[:, order]
    Gam = Gam @ V
    F = F @ V
    sgn = np.where(F.mean(axis=0) < 0, -1.0, 1.0)
    Gam = Gam * sgn
    F = F * sgn
    return Gam, F


def init_gam(Bt):
    U, s, Vt = np.linalg.svd(Bt.T, full_matrices=False)
    return U[:, :K]


def fit(t0, t1, Gam0=None, tol=1e-9, maxit=5000):
    Gt, Bt = G[t0:t1], B[t0:t1]
    Gam = init_gam(Bt) if Gam0 is None else Gam0.copy()
    F = solve_F(Gam, Gt, Bt)
    Gam, F = normalize(Gam, F)
    for _ in range(maxit):
        F = solve_F(Gam, Gt, Bt)
        Gn = solve_Gam(F, Gt, Bt)
        Gn, F = normalize(Gn, F)
        d = np.max(np.abs(Gn - Gam))
        Gam = Gn
        if d < tol:
            break
    F = solve_F(Gam, Gt, Bt)
    Gam, F = normalize(Gam, F)
    return Gam, F


def gam_frame(Gam, extra):
    rows = []
    for k in range(K):
        for i, name in enumerate(INSTR):
            rows.append(dict(extra, instrument=name, factor=k + 1, gamma=float(Gam[i, k])))
    return rows


first_fc = int(np.where(dates == np.datetime64("2006-08-31"))[0][0]) if (dates == np.datetime64("2006-08-31")).any() else 36
start = 0

oos_parts, fac_oos, train_rows, gam_rows = [], [], [], []
Gprev = None
for t in range(first_fc, T_all):
    Gam, F = fit(0, t, Gprev)
    Gprev = Gam
    fbar = F.mean(axis=0)
    Z = Zs[t]
    y = ys[t]
    D = Z @ Gam
    freal = np.linalg.lstsq(D, y, rcond=None)[0]
    fitted = D @ freal
    expected = D @ fbar
    sl = slice(bounds[t], bounds[t + 1])
    p = pd.DataFrame({
        "cusip": df["cusip"].values[sl],
        "date": df["date"].values[sl],
        "actual": y,
        "fitted": fitted,
        "expected": expected,
        "r_exc": df["r_exc"].values[sl],
        "scale_den": df["scale_den"].values[sl],
    })
    oos_parts.append(p)
    fac_oos.append(dict(date=dates[t], **{f"f{k+1}": float(freal[k]) for k in range(K)}))
    tf = pd.DataFrame(F, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(F.shape[0]))
    tf.insert(0, "date", dates[t])
    train_rows.append(tf)
    gam_rows.extend(gam_frame(Gam, {"refit_month": pd.Timestamp(dates[t]).strftime("%Y-%m")}))

pd.concat(oos_parts, ignore_index=True).to_parquet(f"{OUT}/oos_predictions.parquet", index=False)
pd.DataFrame(fac_oos).to_parquet(f"{OUT}/factors_oos.parquet", index=False)
pd.concat(train_rows, ignore_index=True).to_parquet(f"{OUT}/train_factors.parquet", index=False)
pd.DataFrame(gam_rows)[["refit_month", "instrument", "factor", "gamma"]].to_parquet(
    f"{OUT}/gammas.parquet", index=False)

# in-sample
Gam, F = fit(0, T_all)
fit_in = np.empty(len(df))
for t in range(T_all):
    fit_in[bounds[t]:bounds[t + 1]] = Zs[t] @ Gam @ F[t]
pd.DataFrame({"cusip": df["cusip"].values, "date": df["date"].values,
              "actual": yall, "fitted": fit_in}).to_parquet(f"{OUT}/in_sample_fit.parquet", index=False)
pd.DataFrame(gam_frame(Gam, {}))[["instrument", "factor", "gamma"]].to_parquet(
    f"{OUT}/in_sample_gammas.parquet", index=False)
