import os
import numpy as np
import pandas as pd

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
INSTR = CHARS + ["const"]
K = 5
L = len(INSTR)

df = pd.read_parquet("/inputs/prepared_panel.parquet",
                     columns=["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"])
df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp("M").astype("datetime64[ns]")
df = df[np.isfinite(df["r_dts"])].copy()
df[CHARS] = df[CHARS].fillna(0.0)
df = df.sort_values(["date", "cusip"]).reset_index(drop=True)

dates = sorted(df["date"].unique())
Zs, ys, idx = [], [], []
for d in dates:
    ii = np.where(df["date"].values == d)[0]
    idx.append(ii)
    Z = np.column_stack([df.loc[ii, CHARS].values, np.ones(len(ii))])
    Zs.append(Z)
    ys.append(df.loc[ii, "r_dts"].values)
T = len(dates)
ZtZ = np.array([Z.T @ Z for Z in Zs])
Zty = np.array([Z.T @ y for Z, y in zip(Zs, ys)])


def normalize(G, F):
    # F: T x K
    Q, R = np.linalg.qr(G)
    Fr = F @ R.T  # factors in Q basis: f' = R f
    M = Fr.T @ Fr / Fr.shape[0]
    w, V = np.linalg.eigh(M)
    o = np.argsort(-w)
    V = V[:, o]
    G2 = Q @ V
    F2 = Fr @ V
    s = np.where(F2.mean(0) < 0, -1.0, 1.0)
    return G2 * s, F2 * s


def fit(ts, tol=1e-9, maxit=3000):
    A = ZtZ[ts]
    b = Zty[ts]
    n = len(ts)
    # init: SVD of Z'y
    U, S, Vt = np.linalg.svd(b.T @ np.eye(1) if False else b.T, full_matrices=False)
    G = Vt[:K].T.copy()
    F = None
    for it in range(maxit):
        # factor step
        GAG = np.einsum("ia,sij,jb->sab", G, A, G)
        rhs = np.einsum("ia,si->sa", G, b)
        F = np.linalg.solve(GAG, rhs[:, :, None])[:, :, 0]
        # gamma step
        ff = np.einsum("sa,sb->sab", F, F)
        LHS = np.einsum("sij,sab->iajb", A, ff).reshape(L * K, L * K)
        RHS = np.einsum("si,sa->ia", b, F).reshape(L * K)
        Gn = np.linalg.solve(LHS, RHS).reshape(L, K)
        Gn, Fn = normalize(Gn, F)
        diff = np.max(np.abs(Gn - G))
        G = Gn
        F = Fn
        if diff < tol:
            break
    # final factor update with normalized G
    GAG = np.einsum("ia,sij,jb->sab", G, A, G)
    rhs = np.einsum("ia,si->sa", G, b)
    F = np.linalg.solve(GAG, rhs[:, :, None])[:, :, 0]
    G, F = normalize(G, F)
    return G, F


def gam_df(G, extra):
    rows = []
    for i, nm in enumerate(INSTR):
        for k in range(K):
            r = dict(extra)
            r.update(instrument=nm, factor=k + 1, gamma=float(G[i, k]))
            rows.append(r)
    return rows


os.makedirs("/output", exist_ok=True)
fcols = [f"f{k+1}" for k in range(K)]

start = 36
oos_parts, fo_rows, tf_parts, g_rows = [], [], [], []
for t in range(start, T):
    G, F = fit(list(range(t)))
    mu = F.mean(0)
    D = Zs[t] @ G
    y = ys[t]
    freal = np.linalg.lstsq(D, y, rcond=None)[0]
    fitted = D @ freal
    expected = D @ mu
    ii = idx[t]
    part = pd.DataFrame({
        "cusip": df.loc[ii, "cusip"].values,
        "date": dates[t],
        "actual": y,
        "fitted": fitted,
        "expected": expected,
        "r_exc": df.loc[ii, "r_exc"].values,
        "scale_den": df.loc[ii, "scale_den"].values,
    })
    oos_parts.append(part)
    fo_rows.append([dates[t]] + list(freal))
    tf = pd.DataFrame(F, columns=fcols)
    tf.insert(0, "position", np.arange(t))
    tf.insert(0, "date", dates[t])
    tf_parts.append(tf)
    g_rows += gam_df(G, {"refit_month": pd.Timestamp(dates[t]).strftime("%Y-%m")})

pd.concat(oos_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
pd.DataFrame(fo_rows, columns=["date"] + fcols).to_parquet("/output/factors_oos.parquet", index=False)
pd.concat(tf_parts, ignore_index=True).to_parquet("/output/train_factors.parquet", index=False)
pd.DataFrame(g_rows)[["refit_month", "instrument", "factor", "gamma"]].to_parquet(
    "/output/gammas.parquet", index=False)

# in-sample
G, F = fit(list(range(T)))
parts = []
for t in range(T):
    ii = idx[t]
    D = Zs[t] @ G
    parts.append(pd.DataFrame({
        "cusip": df.loc[ii, "cusip"].values,
        "date": dates[t],
        "actual": ys[t],
        "fitted": D @ F[t],
    }))
pd.concat(parts, ignore_index=True).to_parquet("/output/in_sample_fit.parquet", index=False)
pd.DataFrame(gam_df(G, {}))[["instrument", "factor", "gamma"]].to_parquet(
    "/output/in_sample_gammas.parquet", index=False)
