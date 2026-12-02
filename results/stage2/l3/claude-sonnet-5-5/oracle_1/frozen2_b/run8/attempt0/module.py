import numpy as np
import pandas as pd
import os

CHARS = ["age","coupon","fce_val","bp","dte","mom6_eq","ep","mcap","eq_vol","firm_debt",
         "mom6_m","mom6_ind","mom6_rat","bk_lev","mkt_lev","turn_vol","op_lev","prof",
         "prof_chg","rating","d2d","bond_skew_m","mom6_spread","spread_to_d2d",
         "bond_vol_m","var_m","vix_beta","oas","spread_dur"]
INSTR = CHARS + ["const"]
K = 5
L = 30

df = pd.read_parquet("/inputs/prepared_panel.parquet",
                     columns=["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"])
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.dropna(subset=["r_dts"]).copy()
df[CHARS] = df[CHARS].fillna(0.0)
df = df.sort_values(["date", "cusip"], kind="mergesort").reset_index(drop=True)
df["const"] = 1.0

dates = np.sort(df["date"].unique())
T = len(dates)
Zs, ys, idxs = [], [], []
grp = df.groupby("date", sort=True).indices
for d in dates:
    ix = grp[d]
    idxs.append(ix)
    Zs.append(df.loc[ix, INSTR].to_numpy(float))
    ys.append(df.loc[ix, "r_dts"].to_numpy(float))
A = np.stack([Z.T @ Z for Z in Zs])             # T x 30 x 30
B = np.stack([Z.T @ y for Z, y in zip(Zs, ys)])  # T x 30
Nn = np.array([len(y) for y in ys], float)


def solve(M, b):
    try:
        return np.linalg.solve(M, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(M, b, rcond=None)[0]


def est_factors(G, As, Bs):
    M = np.einsum("lk,sli,im->skm", G, As, G, optimize=True)  # s,5,5
    r = np.einsum("lk,sl->sk", G, Bs)                          # s,5
    out = np.empty_like(r)
    for s in range(len(r)):
        out[s] = solve(M[s], r[s])
    return out.T  # 5 x S


def est_gamma(F, As, Bs):
    Ft = F.T
    big = np.einsum("sij,sk,sl->ikjl", As, Ft, Ft, optimize=True).reshape(L * K, L * K)
    rhs = np.einsum("si,sk->ik", Bs, Ft).reshape(L * K)
    return solve(big, rhs).reshape(L, K)


def rotate(G, F):
    R = np.linalg.cholesky(G.T @ G).T  # upper
    M = R @ F @ F.T @ R.T
    M = (M + M.T) / 2
    U, S, Vt = np.linalg.svd(M)
    G2 = G @ np.linalg.solve(R, U)
    F2 = U.T @ R @ F
    m = F2.mean(axis=1)
    neg = m < 0
    F2[neg, :] *= -1
    G2[:, neg] *= -1
    return G2, F2


def als(G, F, As, Bs, max_iter):
    for _ in range(max_iter):
        Fn = est_factors(G, As, Bs)
        Gn = est_gamma(Fn, As, Bs)
        Gr, Fr = rotate(Gn, Fn)
        diff = max(np.max(np.abs(Gr - G)), np.max(np.abs(Fr - F)))
        G, F = Gr, Fr
        if diff <= 1e-4:
            break
    return G, F


def init_svd(As_n, Bs, N):
    Q = (Bs / N[:, None]).T  # 30 x S
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    return U[:, :K].copy(), (S[:K, None] * Vt[:K, :]).copy()


T0 = 36
os.makedirs("/output", exist_ok=True)

# ---- expanding window ----
pred_parts, fac_rows, train_rows, gam_rows = [], [], [], []
G = F = None
for t in range(T0, T):
    As, Bs = A[:t], B[:t]
    if G is None:
        G0, F0 = init_svd(As, Bs, Nn[:t])
    else:
        G0 = G
        F0 = np.hstack([F, F.mean(axis=1, keepdims=True)])
    G, F = als(G0, F0, As, Bs, 2001)
    # forecast month t
    Z, y, ix = Zs[t], ys[t], idxs[t]
    D = Z @ G
    expected = D @ F.mean(axis=1)
    freal = np.linalg.lstsq(D, y, rcond=None)[0]
    fitted = D @ freal
    sub = df.loc[ix, ["cusip", "date", "r_exc", "scale_den"]].copy()
    sub["actual"] = y
    sub["fitted"] = fitted
    sub["expected"] = expected
    pred_parts.append(sub[["cusip", "date", "actual", "fitted", "expected", "r_exc", "scale_den"]])
    fac_rows.append([dates[t]] + list(freal))
    for p in range(F.shape[1]):
        train_rows.append([dates[t], p] + list(F[:, p]))
    rm = pd.Timestamp(dates[t]).strftime("%Y-%m")
    for i, nm in enumerate(INSTR):
        for k in range(K):
            gam_rows.append([rm, nm, k + 1, G[i, k]])
    # F kept as training history of this fit (columns 0..t-1)

fcols = [f"f{k+1}" for k in range(K)]
pd.concat(pred_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
pd.DataFrame(fac_rows, columns=["date"] + fcols).to_parquet("/output/factors_oos.parquet", index=False)
pd.DataFrame(train_rows, columns=["date", "position"] + fcols).to_parquet("/output/train_factors.parquet", index=False)
pd.DataFrame(gam_rows, columns=["refit_month", "instrument", "factor", "gamma"]).to_parquet(
    "/output/gammas.parquet", index=False)

# ---- full sample ----
G0, F0 = init_svd(A, B, Nn)
Gf, Ff = als(G0, F0, A, B, 1001)
fit = np.empty(len(df))
for s in range(T):
    fit[idxs[s]] = Zs[s] @ Gf @ Ff[:, s]
out = df[["cusip", "date"]].copy()
out["actual"] = df["r_dts"].to_numpy()
out["fitted"] = fit
out.to_parquet("/output/in_sample_fit.parquet", index=False)
rows = [[nm, k + 1, Gf[i, k]] for i, nm in enumerate(INSTR) for k in range(K)]
pd.DataFrame(rows, columns=["instrument", "factor", "gamma"]).to_parquet(
    "/output/in_sample_gammas.parquet", index=False)
