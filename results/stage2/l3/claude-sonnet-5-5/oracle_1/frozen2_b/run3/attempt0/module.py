import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
import os

K = 5
TOL = 1e-4
os.makedirs("/output", exist_ok=True)

df = pd.read_parquet("/inputs/prepared_panel.parquet")
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
non_char = {"cusip", "date", "r_dts", "r_exc", "scale_den"}
chars = [c for c in df.columns if c not in non_char]
df = df.dropna(subset=["r_dts"]).copy()
df[chars] = df[chars].fillna(0.0)
df = df.sort_values(["date", "cusip"]).reset_index(drop=True)
names = chars + ["const"]
P = len(names)

dates = np.sort(df["date"].unique())
T = len(dates)
Zs, ys, idxs = [], [], []
for d in dates:
    ix = np.where(df["date"].values == d)[0]
    idxs.append(ix)
    Z = np.column_stack([df.loc[ix, chars].values.astype(float), np.ones(len(ix))])
    Zs.append(Z)
    ys.append(df.loc[ix, "r_dts"].values.astype(float))
ZtZ = np.stack([Z.T @ Z for Z in Zs])            # (T,P,P)
Zty = np.stack([Z.T @ y for Z, y in zip(Zs, ys)])  # (T,P)
Ns = np.array([len(y) for y in ys], dtype=float)


def solve_sym(A, b):
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def init_svd(n):
    Q = (Zty[:n] / Ns[:n, None]).T  # P x n
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    G = U[:, :K].copy()
    F = S[:K, None] * Vt[:K, :]
    return G, F


def factor_step(G, n):
    F = np.empty((K, n))
    for s in range(n):
        A = G.T @ ZtZ[s] @ G
        b = G.T @ Zty[s]
        F[:, s] = solve_sym(A, b)
    return F


def gamma_step(F, n):
    W = np.einsum("ls,ns->sln", F, F).reshape(n, K * K)
    A = (ZtZ[:n].reshape(n, P * P).T @ W).reshape(P, P, K, K)
    A = A.transpose(0, 2, 1, 3).reshape(P * K, P * K)
    b = (Zty[:n].T @ F.T).reshape(P * K)
    g = solve_sym(A, b)
    return g.reshape(P, K)


def rotate(G, F):
    M = G.T @ G
    R = np.linalg.cholesky(M).T
    C = R @ F @ F.T @ R.T
    C = (C + C.T) / 2
    U, S, Vt = np.linalg.svd(C)
    Gn = G @ solve_triangular(R, U, lower=False) if False else G @ np.linalg.solve(R, U)
    Fn = U.T @ R @ F
    m = Fn.mean(axis=1)
    neg = m < 0
    Fn[neg, :] *= -1
    Gn[:, neg] *= -1
    return Gn, Fn


def fit(G, F, n, max_iter):
    for it in range(max_iter):
        Fn = factor_step(G, n)
        Gn = gamma_step(Fn, n)
        Gn, Fn = rotate(Gn, Fn)
        change = max(np.abs(Gn - G).max(), np.abs(Fn - F).max())
        G, F = Gn, Fn
        if change <= TOL:
            break
    return G, F


# ---------------- expanding-window OOS ----------------
start0 = np.where(dates >= np.datetime64("2003-08-01"))[0][0]
assert start0 == 0
first_fc = np.where(dates >= np.datetime64("2006-08-01"))[0][0]
n0 = first_fc  # training months before first forecast

oos_parts, fac_rows, train_rows, gam_rows = [], [], [], []
G = F = None
for t in range(first_fc, T):
    n = t
    if G is None:
        G0, F0 = init_svd(n)
    else:
        G0 = G
        F0 = np.column_stack([F, F.mean(axis=1)])
    G, F = fit(G0, F0, n, 2001)

    D = Zs[t] @ G
    y = ys[t]
    freal = np.linalg.lstsq(D, y, rcond=None)[0]
    fitted = D @ freal
    expected = D @ F.mean(axis=1)
    ix = idxs[t]
    sub = df.loc[ix, ["cusip", "date", "r_exc", "scale_den"]].copy()
    sub["actual"] = y
    sub["fitted"] = fitted
    sub["expected"] = expected
    oos_parts.append(sub[["cusip", "date", "actual", "fitted", "expected", "r_exc", "scale_den"]])

    fac_rows.append([dates[t]] + list(freal))
    for pos in range(n):
        train_rows.append([dates[t], pos] + list(F[:, pos]))
    rm = pd.Timestamp(dates[t]).strftime("%Y-%m")
    for i, nm in enumerate(names):
        for k in range(K):
            gam_rows.append([rm, nm, k + 1, G[i, k]])

fcols = [f"f{k+1}" for k in range(K)]
pd.concat(oos_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
fo = pd.DataFrame(fac_rows, columns=["date"] + fcols)
fo["date"] = pd.to_datetime(fo["date"]).astype("datetime64[ns]")
fo.to_parquet("/output/factors_oos.parquet", index=False)
tf = pd.DataFrame(train_rows, columns=["date", "position"] + fcols)
tf["date"] = pd.to_datetime(tf["date"]).astype("datetime64[ns]")
tf["position"] = tf["position"].astype("int64")
tf.to_parquet("/output/train_factors.parquet", index=False)
pd.DataFrame(gam_rows, columns=["refit_month", "instrument", "factor", "gamma"]).to_parquet(
    "/output/gammas.parquet", index=False)

# ---------------- full-sample fit ----------------
G0, F0 = init_svd(T)
Gf, Ff = fit(G0, F0, T, 1001)
fitted_all = np.empty(len(df))
for s in range(T):
    fitted_all[idxs[s]] = Zs[s] @ Gf @ Ff[:, s]
ins = pd.DataFrame({"cusip": df["cusip"].values, "date": df["date"].values,
                    "actual": df["r_dts"].values, "fitted": fitted_all})
ins.to_parquet("/output/in_sample_fit.parquet", index=False)
rows = [[nm, k + 1, Gf[i, k]] for i, nm in enumerate(names) for k in range(K)]
pd.DataFrame(rows, columns=["instrument", "factor", "gamma"]).to_parquet(
    "/output/in_sample_gammas.parquet", index=False)
