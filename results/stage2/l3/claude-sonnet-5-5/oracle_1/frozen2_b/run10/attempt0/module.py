import numpy as np
import pandas as pd

K = 5
CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
INSTR = CHARS + ["const"]
L = len(INSTR)

cols = ["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"]
df = pd.read_parquet("/inputs/prepared_panel.parquet", columns=cols)
df["date"] = pd.to_datetime(df["date"]).dt.as_unit("ns")
df[CHARS] = df[CHARS].fillna(0.0)
df = df[df["r_dts"].notna()].sort_values(["date", "cusip"]).reset_index(drop=True)

dates = np.sort(df["date"].unique())
T_all = len(dates)
Zs, ys, idxs = [], [], []
for d in dates:
    sub = df[df["date"] == d]
    Z = np.column_stack([sub[CHARS].to_numpy(float), np.ones(len(sub))])
    Zs.append(Z)
    ys.append(sub["r_dts"].to_numpy(float))
    idxs.append(sub.index.to_numpy())
ZZ_all = np.array([Z.T @ Z for Z in Zs])
Zy_all = np.array([Z.T @ y for Z, y in zip(Zs, ys)])


def solve(A, b):
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A) @ b


def update_factors(G, ZZ, Zy):
    A = G.T @ (ZZ @ G)                      # (T,K,K)
    b = np.einsum("lk,sl->sk", G, Zy)       # (T,K)
    try:
        f = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        f = np.array([np.linalg.pinv(A[i]) @ b[i] for i in range(len(b))])
    return f.T  # K x T


def update_gamma(F, ZZ, Zy):
    T = F.shape[1]
    W = (F.T[:, :, None] * F.T[:, None, :]).reshape(T, K * K)
    M = (ZZ.reshape(T, L * L).T @ W).reshape(L, L, K, K)   # l,m,k,j
    M = M.transpose(0, 2, 1, 3).reshape(L * K, L * K)
    rhs = (Zy.T @ F.T).reshape(L * K)                      # l,k
    return solve(M, rhs).reshape(L, K)


def rotate(G, F):
    R = np.linalg.cholesky(G.T @ G).T
    Rinv = np.linalg.inv(R)
    M = R @ F @ F.T @ R.T
    U, _, _ = np.linalg.svd(M)
    G = G @ Rinv @ U
    F = U.T @ R @ F
    neg = F.mean(axis=1) < 0
    F[neg, :] *= -1
    G[:, neg] *= -1
    return G, F


def als(G, F, ZZ, Zy, maxit, tol=1e-4):
    for _ in range(maxit):
        G0, F0 = G, F
        F = update_factors(G, ZZ, Zy)
        G = update_gamma(F, ZZ, Zy)
        G, F = rotate(G, F)
        if max(np.abs(G - G0).max(), np.abs(F - F0).max()) <= tol:
            break
    return G, F


def init_svd(ZZ, Zy, ns):
    Q = (Zy / ns[:, None]).T  # L x T
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    return U[:, :K].copy(), S[:K, None] * Vt[:K, :]


ns_all = np.array([len(y) for y in ys], float)

# ---------- expanding window ----------
T0 = 36
pred_parts, fac_rows, train_rows, gam_rows = [], [], [], []
G = F = None
for t in range(T0, T_all):
    ZZ, Zy = ZZ_all[:t], Zy_all[:t]
    if G is None:
        G, F = init_svd(ZZ, Zy, ns_all[:t])
        G, F = als(G, F, ZZ, Zy, 2001)
    else:
        F = np.column_stack([F, F.mean(axis=1)])
        G, F = als(G, F, ZZ, Zy, 2001)
    d = pd.Timestamp(dates[t])
    Zt, yt = Zs[t], ys[t]
    D = Zt @ G
    fmean = F.mean(axis=1)
    expected = D @ fmean
    freal = np.linalg.lstsq(D, yt, rcond=None)[0]
    fitted = D @ freal
    sub = df.loc[idxs[t], ["cusip", "date", "r_exc", "scale_den"]].copy()
    sub["actual"] = yt
    sub["fitted"] = fitted
    sub["expected"] = expected
    pred_parts.append(sub[["cusip", "date", "actual", "fitted", "expected", "r_exc", "scale_den"]])
    fac_rows.append([d] + list(freal))
    tf = pd.DataFrame(F.T, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(t))
    tf.insert(0, "date", d)
    train_rows.append(tf)
    ym = d.strftime("%Y-%m")
    gam_rows.append(pd.DataFrame({
        "refit_month": ym,
        "instrument": np.repeat(INSTR, K),
        "factor": np.tile(np.arange(1, K + 1), L),
        "gamma": G.reshape(-1)}))

import os
os.makedirs("/output", exist_ok=True)
pd.concat(pred_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
pd.DataFrame(fac_rows, columns=["date"] + [f"f{k+1}" for k in range(K)]).to_parquet(
    "/output/factors_oos.parquet", index=False)
pd.concat(train_rows, ignore_index=True).to_parquet("/output/train_factors.parquet", index=False)
pd.concat(gam_rows, ignore_index=True).to_parquet("/output/gammas.parquet", index=False)

# ---------- full sample ----------
Gf, Ff = init_svd(ZZ_all, Zy_all, ns_all)
Gf, Ff = als(Gf, Ff, ZZ_all, Zy_all, 1001)
out = df[["cusip", "date", "r_dts"]].rename(columns={"r_dts": "actual"}).copy()
fit = np.zeros(len(df))
for s in range(T_all):
    fit[idxs[s]] = Zs[s] @ Gf @ Ff[:, s]
out["fitted"] = fit
out.to_parquet("/output/in_sample_fit.parquet", index=False)
pd.DataFrame({"instrument": np.repeat(INSTR, K),
              "factor": np.tile(np.arange(1, K + 1), L),
              "gamma": Gf.reshape(-1)}).to_parquet("/output/in_sample_gammas.parquet", index=False)
