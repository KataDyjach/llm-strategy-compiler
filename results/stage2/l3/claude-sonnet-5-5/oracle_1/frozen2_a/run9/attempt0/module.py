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
P = 30

df = pd.read_parquet(INP, columns=["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"])
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df[np.isfinite(df["r_dts"].values)].copy()
df[CHARS] = df[CHARS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
df = df.sort_values(["date", "cusip"]).reset_index(drop=True)

dates = np.array(sorted(df["date"].unique()))
groups = {}
idx_by_date = df.groupby("date").indices
Zs, ys = {}, {}
ZZ, Zy = {}, {}
Xall = df[CHARS].values
Yall = df["r_dts"].values
for d in dates:
    ix = idx_by_date[d]
    Z = np.hstack([Xall[ix], np.ones((len(ix), 1))])
    y = Yall[ix]
    Zs[d] = Z
    ys[d] = y
    ZZ[d] = Z.T @ Z
    Zy[d] = Z.T @ y


def normalize(G, F):
    # G: P x K, F: T x K
    Q, R = np.linalg.qr(G)
    F = F @ R.T
    G = Q
    T = F.shape[0]
    M = F.T @ F / T
    w, V = np.linalg.eigh(M)
    o = np.argsort(-w)
    V = V[:, o]
    G = G @ V
    F = F @ V
    s = np.where(F.mean(axis=0) < 0, -1.0, 1.0)
    G = G * s
    F = F * s
    return G, F


def solve_F(G, zz, zy):
    A = np.einsum("pk,spq,ql->skl", G, zz, G)
    b = np.einsum("pk,sp->sk", G, zy)
    return np.linalg.solve(A, b[..., None])[..., 0]


def solve_G(F, zz, zy):
    ff = np.einsum("sk,sl->skl", F, F)
    A = np.einsum("sij,skl->ikjl", zz, ff).reshape(P * K, P * K)
    b = np.einsum("si,sk->ik", zy, F).reshape(P * K)
    try:
        g = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        g = np.linalg.lstsq(A, b, rcond=None)[0]
    return g.reshape(P, K)


def fit(ds, G0=None, tol=1e-9, maxit=3000):
    zz = np.stack([ZZ[d] for d in ds])
    zy = np.stack([Zy[d] for d in ds])
    if G0 is None:
        M = zy.T  # P x T
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        G = U[:, :K]
    else:
        G = G0.copy()
    F = solve_F(G, zz, zy)
    G, F = normalize(G, F)
    for it in range(maxit):
        Gold = G
        F = solve_F(G, zz, zy)
        Gn = solve_G(F, zz, zy)
        G, F = normalize(Gn, F)
        if np.max(np.abs(G - Gold)) < tol:
            break
    F = solve_F(G, zz, zy)
    G, F = normalize(G, F)
    return G, F


def ls_f(D, y):
    f = np.linalg.lstsq(D, y, rcond=None)[0]
    return f


# ---------------- out-of-sample ----------------
start = np.datetime64("2003-08-01")
first_fc = pd.Timestamp("2006-08-01")
last_fc = pd.Timestamp("2020-09-30")
fc_dates = [d for d in dates if pd.Timestamp(d) >= first_fc and pd.Timestamp(d) <= last_fc]

pred_parts, fac_rows, train_rows, gam_rows = [], [], [], []
G_prev = None
for t in fc_dates:
    ds = [d for d in dates if d < t and d >= start]
    G, F = fit(ds, G_prev)
    G_prev = G
    fbar = F.mean(axis=0)
    ix = idx_by_date[t]
    D = Zs[t] @ G
    y = ys[t]
    freal = ls_f(D, y)
    fitted = D @ freal
    expected = D @ fbar
    sub = df.iloc[ix]
    pred_parts.append(pd.DataFrame({
        "cusip": sub["cusip"].values, "date": sub["date"].values,
        "actual": y, "fitted": fitted, "expected": expected,
        "r_exc": sub["r_exc"].values, "scale_den": sub["scale_den"].values}))
    fac_rows.append([t] + list(freal))
    tf = pd.DataFrame(F, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(len(ds)))
    tf.insert(0, "date", t)
    train_rows.append(tf)
    rm = pd.Timestamp(t).strftime("%Y-%m")
    gdf = pd.DataFrame({
        "refit_month": rm,
        "instrument": np.repeat(INSTR, K),
        "factor": np.tile(np.arange(1, K + 1), P),
        "gamma": G.reshape(-1)})
    gam_rows.append(gdf)

pd.concat(pred_parts, ignore_index=True).to_parquet(f"{OUT}/oos_predictions.parquet", index=False)
fo = pd.DataFrame(fac_rows, columns=["date"] + [f"f{k+1}" for k in range(K)])
fo.to_parquet(f"{OUT}/factors_oos.parquet", index=False)
pd.concat(train_rows, ignore_index=True).to_parquet(f"{OUT}/train_factors.parquet", index=False)
pd.concat(gam_rows, ignore_index=True).to_parquet(f"{OUT}/gammas.parquet", index=False)

# ---------------- in-sample ----------------
G, F = fit(list(dates), G_prev)
parts = []
for i, d in enumerate(dates):
    ix = idx_by_date[d]
    sub = df.iloc[ix]
    fitted = (Zs[d] @ G) @ F[i]
    parts.append(pd.DataFrame({"cusip": sub["cusip"].values, "date": sub["date"].values,
                               "actual": ys[d], "fitted": fitted}))
pd.concat(parts, ignore_index=True).to_parquet(f"{OUT}/in_sample_fit.parquet", index=False)
pd.DataFrame({
    "instrument": np.repeat(INSTR, K),
    "factor": np.tile(np.arange(1, K + 1), P),
    "gamma": G.reshape(-1)}).to_parquet(f"{OUT}/in_sample_gammas.parquet", index=False)
