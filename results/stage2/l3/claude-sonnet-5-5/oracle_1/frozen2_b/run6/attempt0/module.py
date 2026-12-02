import numpy as np
import pandas as pd
import os

K = 5
CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
INSTR = CHARS + ["const"]
TOL = 1e-4

df = pd.read_parquet("/inputs/prepared_panel.parquet",
                     columns=["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"])
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.dropna(subset=["r_dts"]).reset_index(drop=True)
df[CHARS] = df[CHARS].fillna(0.0)
df = df.sort_values(["date", "cusip"], kind="mergesort").reset_index(drop=True)

dates = np.sort(df["date"].unique())
T = len(dates)
Zfull = np.column_stack([df[CHARS].to_numpy(float), np.ones(len(df))])
yfull = df["r_dts"].to_numpy(float)
didx = np.searchsorted(dates, df["date"].to_numpy())
bounds = np.searchsorted(didx, np.arange(T + 1))
Zs = [Zfull[bounds[i]:bounds[i + 1]] for i in range(T)]
ys = [yfull[bounds[i]:bounds[i + 1]] for i in range(T)]
ZZ = np.array([z.T @ z for z in Zs])            # T x 30 x 30
Zy = np.array([z.T @ y for z, y in zip(Zs, ys)])  # T x 30
Ns = np.array([len(y) for y in ys], float)
L = Zfull.shape[1]


def init_svd(idx):
    Q = (Zy[idx] / Ns[idx][:, None]).T  # 30 x n
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    G = U[:, :K].copy()
    F = S[:K, None] * Vt[:K, :]
    return G, F


def factor_step(G, idx):
    A = np.einsum("ik,sij,jl->skl", G, ZZ[idx], G, optimize=True)
    b = np.einsum("ik,si->sk", G, Zy[idx], optimize=True)
    F = np.empty((K, len(idx)))
    for j in range(len(idx)):
        F[:, j] = np.linalg.lstsq(A[j], b[j], rcond=None)[0]
    return F


def gamma_step(F, idx):
    T_ = len(idx)
    ff = np.einsum("ks,ls->skl", F, F).reshape(T_, K * K)
    zz = ZZ[idx].reshape(T_, L * L)
    A = (zz.T @ ff).reshape(L, L, K, K).transpose(0, 2, 1, 3).reshape(L * K, L * K)
    b = (Zy[idx].T @ F.T).reshape(L * K)
    g = np.linalg.lstsq(A, b, rcond=None)[0]
    return g.reshape(L, K)


def rotate(G, F):
    GG = G.T @ G
    R = np.linalg.cholesky(GG).T  # upper
    M = R @ F @ F.T @ R.T
    U, S, _ = np.linalg.svd(M)
    Rinv = np.linalg.inv(R)
    G2 = G @ Rinv @ U
    F2 = U.T @ R @ F
    neg = F2.mean(axis=1) < 0
    F2[neg, :] *= -1
    G2[:, neg] *= -1
    return G2, F2


def fit(idx, G, F, maxit):
    for _ in range(maxit):
        Fn = factor_step(G, idx)
        Gn = gamma_step(Fn, idx)
        Gn, Fn = rotate(Gn, Fn)
        delta = max(np.abs(Gn - G).max(), np.abs(Fn - F).max())
        G, F = Gn, Fn
        if delta <= TOL:
            break
    return G, F


# ---------------- expanding-window out-of-sample ----------------
first_train = 36
oos_rows, fac_rows, train_rows, gam_rows = [], [], [], []
G = F = None
for t in range(first_train, T):
    idx = np.arange(t)
    if G is None:
        G0, F0 = init_svd(idx)
    else:
        G0 = G
        F0 = np.column_stack([F, F.mean(axis=1)])
    G, F = fit(idx, G0, F0, 2001)

    Z = Zs[t]
    y = ys[t]
    D = Z @ G
    fm = F.mean(axis=1)
    expected = D @ fm
    freal = np.linalg.lstsq(D, y, rcond=None)[0]
    fitted = D @ freal
    sl = df.iloc[bounds[t]:bounds[t + 1]]
    oos_rows.append(pd.DataFrame({
        "cusip": sl["cusip"].values, "date": sl["date"].values,
        "actual": y, "fitted": fitted, "expected": expected,
        "r_exc": sl["r_exc"].values, "scale_den": sl["scale_den"].values}))
    d = {"date": dates[t]}
    for k in range(K):
        d[f"f{k+1}"] = freal[k]
    fac_rows.append(d)
    tf = pd.DataFrame(F.T, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(t))
    tf.insert(0, "date", dates[t])
    train_rows.append(tf)
    ym = pd.Timestamp(dates[t]).strftime("%Y-%m")
    gam_rows.append(pd.DataFrame({
        "refit_month": ym,
        "instrument": np.repeat(INSTR, K),
        "factor": np.tile(np.arange(1, K + 1), L),
        "gamma": G.reshape(-1)}))

os.makedirs("/output", exist_ok=True)
pd.concat(oos_rows, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
pd.DataFrame(fac_rows).to_parquet("/output/factors_oos.parquet", index=False)
pd.concat(train_rows, ignore_index=True).to_parquet("/output/train_factors.parquet", index=False)
pd.concat(gam_rows, ignore_index=True).to_parquet("/output/gammas.parquet", index=False)

# ---------------- full-sample fit ----------------
idx = np.arange(T)
G0, F0 = init_svd(idx)
Gf, Ff = fit(idx, G0, F0, 1001)
fit_vals = np.empty(len(df))
for s in range(T):
    fit_vals[bounds[s]:bounds[s + 1]] = Zs[s] @ Gf @ Ff[:, s]
pd.DataFrame({"cusip": df["cusip"].values, "date": df["date"].values,
              "actual": yfull, "fitted": fit_vals}).to_parquet(
    "/output/in_sample_fit.parquet", index=False)
pd.DataFrame({"instrument": np.repeat(INSTR, K),
              "factor": np.tile(np.arange(1, K + 1), L),
              "gamma": Gf.reshape(-1)}).to_parquet("/output/in_sample_gammas.parquet", index=False)
