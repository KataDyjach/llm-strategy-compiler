import os
import numpy as np
import pandas as pd

K = 5
TOL = 1e-4
INSTR = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas"]
INSTR = INSTR + ["spread_dur"]
NAMES = INSTR + ["const"]
L = len(NAMES)  # 30

os.makedirs("/output", exist_ok=True)

cols = ["cusip", "date"] + INSTR + ["r_dts", "r_exc", "scale_den"]
df = pd.read_parquet("/inputs/prepared_panel.parquet", columns=cols)
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.dropna(subset=["r_dts"]).sort_values(["date", "cusip"]).reset_index(drop=True)
df[INSTR] = df[INSTR].fillna(0.0)
df["const"] = 1.0

dates = np.sort(df["date"].unique())
T = len(dates)
Zall = df[NAMES].to_numpy(dtype=float)
yall = df["r_dts"].to_numpy(dtype=float)
didx = np.searchsorted(dates, df["date"].to_numpy())
bounds = np.searchsorted(didx, np.arange(T + 1))

Zs = [Zall[bounds[i]:bounds[i + 1]] for i in range(T)]
ys = [yall[bounds[i]:bounds[i + 1]] for i in range(T)]
ZtZ = np.array([z.T @ z for z in Zs])            # T x L x L
Zty = np.array([z.T @ y for z, y in zip(Zs, ys)])  # T x L
Q = np.array([Zty[i] / len(ys[i]) for i in range(T)]).T  # L x T


def solve_factors(G, idx):
    A = np.einsum("lk,slm,mj->skj", G, ZtZ[idx], G)
    b = np.einsum("lk,sl->sk", G, Zty[idx])
    try:
        return np.linalg.solve(A, b[:, :, None])[:, :, 0].T
    except np.linalg.LinAlgError:
        return np.einsum("skj,sj->ks", np.linalg.pinv(A), b)


def solve_gamma(F, idx):
    Fm = F.T  # S x K
    FF = np.einsum("sj,sm->sjm", Fm, Fm).reshape(len(idx), K * K)
    A = (ZtZ[idx].reshape(len(idx), L * L).T @ FF)  # (L*L) x (K*K)
    A = A.reshape(L, L, K, K).transpose(0, 2, 1, 3).reshape(L * K, L * K)
    b = np.einsum("sl,sk->lk", Zty[idx], Fm).reshape(L * K)
    try:
        g = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        g = np.linalg.lstsq(A, b, rcond=None)[0]
    return g.reshape(L, K)


def rotate(G, F):
    R = np.linalg.cholesky(G.T @ G).T  # upper
    M = R @ F @ F.T @ R.T
    M = (M + M.T) / 2
    U, S, _ = np.linalg.svd(M)
    G2 = G @ np.linalg.solve(R, U)
    F2 = U.T @ (R @ F)
    neg = F2.mean(axis=1) < 0
    F2[neg, :] *= -1
    G2[:, neg] *= -1
    return G2, F2


def als(G, F, idx, maxit):
    for _ in range(maxit):
        Fn = solve_factors(G, idx)
        Gn = solve_gamma(Fn, idx)
        Gn, Fn = rotate(Gn, Fn)
        delta = max(np.abs(Gn - G).max(), np.abs(Fn - F).max())
        G, F = Gn, Fn
        if delta <= TOL:
            break
    return G, F


def init_svd(idx):
    U, S, Vt = np.linalg.svd(Q[:, idx], full_matrices=False)
    return U[:, :K].copy(), S[:K, None] * Vt[:K, :]


# ---------- expanding-window OOS ----------
T0 = 36
G = F = None
oos_parts, fac_rows, train_rows, gam_rows = [], [], [], []
for t in range(T0, T):
    idx = np.arange(t)
    if G is None:
        G, F = init_svd(idx)
    else:
        F = np.hstack([F, F.mean(axis=1, keepdims=True)])
    G, F = als(G, F, idx, 2001)

    D = Zs[t] @ G
    y = ys[t]
    f_real = np.linalg.lstsq(D, y, rcond=None)[0]
    fitted = D @ f_real
    expected = D @ F.mean(axis=1)
    sl = slice(bounds[t], bounds[t + 1])
    part = pd.DataFrame({
        "cusip": df["cusip"].values[sl],
        "date": df["date"].values[sl],
        "actual": y,
        "fitted": fitted,
        "expected": expected,
        "r_exc": df["r_exc"].values[sl],
        "scale_den": df["scale_den"].values[sl],
    })
    oos_parts.append(part)
    fac_rows.append([dates[t]] + list(f_real))
    tf = pd.DataFrame(F.T, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(F.shape[1]))
    tf.insert(0, "date", dates[t])
    train_rows.append(tf)
    rm = pd.Timestamp(dates[t]).strftime("%Y-%m")
    gam_rows.append(pd.DataFrame({
        "refit_month": rm,
        "instrument": np.repeat(NAMES, K),
        "factor": np.tile(np.arange(1, K + 1), L),
        "gamma": G.reshape(-1),
    }))

pd.concat(oos_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
pd.DataFrame(fac_rows, columns=["date"] + [f"f{k+1}" for k in range(K)]).to_parquet(
    "/output/factors_oos.parquet", index=False)
pd.concat(train_rows, ignore_index=True).to_parquet("/output/train_factors.parquet", index=False)
pd.concat(gam_rows, ignore_index=True).to_parquet("/output/gammas.parquet", index=False)

# ---------- full-sample ----------
idx = np.arange(T)
Gf, Ff = init_svd(idx)
Gf, Ff = als(Gf, Ff, idx, 1001)
fit = np.concatenate([Zs[i] @ Gf @ Ff[:, i] for i in range(T)])
pd.DataFrame({
    "cusip": df["cusip"].values,
    "date": df["date"].values,
    "actual": yall,
    "fitted": fit,
}).to_parquet("/output/in_sample_fit.parquet", index=False)
pd.DataFrame({
    "instrument": np.repeat(NAMES, K),
    "factor": np.tile(np.arange(1, K + 1), L),
    "gamma": Gf.reshape(-1),
}).to_parquet("/output/in_sample_gammas.parquet", index=False)
