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
df = df.dropna(subset=["r_dts"]).reset_index(drop=True)
df[CHARS] = df[CHARS].fillna(0.0)
df["const"] = 1.0
df = df.sort_values(["date", "cusip"]).reset_index(drop=True)

dates = np.array(sorted(df["date"].unique()))
Zs, ys, idxs = {}, {}, {}
ZZ, Zy = {}, {}
grp = df.groupby("date").indices
Zall = df[INSTR].to_numpy(float)
yall = df["r_dts"].to_numpy(float)
for d in dates:
    ix = grp[d]
    idxs[d] = ix
    Z = Zall[ix]
    y = yall[ix]
    Zs[d] = Z
    ys[d] = y
    ZZ[d] = Z.T @ Z
    Zy[d] = Z.T @ y


def normalize(G, F):
    # G: L x K, F: T x K
    Q, R = np.linalg.qr(G)
    F2 = F @ R.T            # f_new = R f
    T = F2.shape[0]
    M = F2.T @ F2 / T
    w, V = np.linalg.eigh(M)
    o = np.argsort(-w)
    V = V[:, o]
    G2 = Q @ V
    F3 = F2 @ V
    s = np.where(F3.mean(axis=0) < 0, -1.0, 1.0)
    return G2 * s, F3 * s


def solve_factors(G, ds):
    F = np.zeros((len(ds), K))
    for i, d in enumerate(ds):
        A = G.T @ ZZ[d] @ G
        b = G.T @ Zy[d]
        F[i] = np.linalg.lstsq(A, b, rcond=None)[0]
    return F


def fit(ds, G0=None, tol=1e-9, maxit=2000):
    if G0 is None:
        S = np.zeros((L, L))
        for d in ds:
            v = Zy[d]
            S += np.outer(v, v)
        w, V = np.linalg.eigh(S)
        G0 = V[:, np.argsort(-w)[:K]]
    G = G0
    ZZa = np.stack([ZZ[d] for d in ds])
    Zya = np.stack([Zy[d] for d in ds])
    F = solve_factors(G, ds)
    G, F = normalize(G, F)
    for it in range(maxit):
        A = np.einsum('sij,sk,sl->ikjl', ZZa, F, F).reshape(L * K, L * K)
        b = np.einsum('si,sk->ik', Zya, F).reshape(L * K)
        g = np.linalg.solve(A, b)
        Gn = g.reshape(L, K)
        Fn = solve_factors(Gn, ds)
        Gn, Fn = normalize(Gn, Fn)
        diff = np.max(np.abs(Gn - G))
        G, F = Gn, Fn
        if diff < tol:
            break
    return G, F


def gamma_rows(G, key_name, key_val):
    rows = []
    for i, ins in enumerate(INSTR):
        for k in range(K):
            rows.append((key_val, ins, k + 1, G[i, k]))
    return rows


os.makedirs("/output", exist_ok=True)
fcols = [f"f{k+1}" for k in range(K)]

first_fc = np.datetime64("2006-08-31")
last_fc = np.datetime64("2020-09-30")
fc_dates = [d for d in dates if first_fc <= d <= last_fc]

pred_parts, fo_rows, tf_parts, gam_rows = [], [], [], []
G_prev = None
for t in fc_dates:
    tr = [d for d in dates if d < t]
    G, F = fit(tr, G_prev)
    G_prev = G
    Z = Zs[t]
    y = ys[t]
    D = Z @ G
    fbar = F.mean(axis=0)
    expected = D @ fbar
    freal = np.linalg.lstsq(D, y, rcond=None)[0]
    fitted = D @ freal
    ix = idxs[t]
    part = pd.DataFrame({
        "cusip": df["cusip"].to_numpy()[ix],
        "date": df["date"].to_numpy()[ix],
        "actual": y,
        "fitted": fitted,
        "expected": expected,
        "r_exc": df["r_exc"].to_numpy()[ix],
        "scale_den": df["scale_den"].to_numpy()[ix],
    })
    pred_parts.append(part)
    fo_rows.append([t] + list(freal))
    tdf = pd.DataFrame(F, columns=fcols)
    tdf.insert(0, "position", np.arange(len(tr)))
    tdf.insert(0, "date", t)
    tf_parts.append(tdf)
    ym = str(pd.Timestamp(t))[:7]
    gam_rows += gamma_rows(G, "refit_month", ym)

pred = pd.concat(pred_parts, ignore_index=True)
pred["date"] = pred["date"].astype("datetime64[ns]")
pred.to_parquet("/output/oos_predictions.parquet", index=False)

fo = pd.DataFrame(fo_rows, columns=["date"] + fcols)
fo["date"] = fo["date"].astype("datetime64[ns]")
fo.to_parquet("/output/factors_oos.parquet", index=False)

tf = pd.concat(tf_parts, ignore_index=True)
tf["date"] = tf["date"].astype("datetime64[ns]")
tf["position"] = tf["position"].astype("int64")
tf.to_parquet("/output/train_factors.parquet", index=False)

gd = pd.DataFrame(gam_rows, columns=["refit_month", "instrument", "factor", "gamma"])
gd.to_parquet("/output/gammas.parquet", index=False)

# in-sample
G, F = fit(list(dates), G_prev)
fit_vals = np.zeros(len(df))
for i, d in enumerate(dates):
    ix = idxs[d]
    fit_vals[ix] = Zs[d] @ G @ F[i]
ins = pd.DataFrame({
    "cusip": df["cusip"].to_numpy(),
    "date": df["date"].to_numpy(),
    "actual": yall,
    "fitted": fit_vals,
})
ins["date"] = ins["date"].astype("datetime64[ns]")
ins.to_parquet("/output/in_sample_fit.parquet", index=False)

rows = gamma_rows(G, "", "")
ig = pd.DataFrame([(r[1], r[2], r[3]) for r in rows], columns=["instrument", "factor", "gamma"])
ig.to_parquet("/output/in_sample_gammas.parquet", index=False)
