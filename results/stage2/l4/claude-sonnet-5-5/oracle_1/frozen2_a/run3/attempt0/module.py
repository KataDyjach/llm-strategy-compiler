import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189
GAMMAS = [round(0.1 * i, 1) for i in range(10)]
FC = ["f1", "f2", "f3", "f4", "f5"]


def sharpe(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(12)) if sd > 0 else np.nan


def per(s):
    return pd.to_datetime(s).dt.to_period("M")


def main():
    pred = pd.read_parquet(IN + "oos_predictions.parquet", columns=["cusip", "date", "actual", "expected"])
    pred["date"] = pd.to_datetime(pred["date"])
    pred = pred.dropna(subset=["expected", "actual"])
    pred["p"] = pred["date"].dt.to_period("M")

    gam = pd.read_parquet(IN + "gammas.parquet")
    gam["p"] = pd.to_datetime(gam["refit_month"]).dt.to_period("M")
    tr = pd.read_parquet(IN + "train_factors.parquet")
    tr["p"] = per(tr["date"])
    tr = tr.sort_values(["p", "position"])

    instr_all = list(pd.unique(gam["instrument"]))
    char_cols = [c for c in instr_all if c.lower() not in ("const", "constant")]
    const_name = [c for c in instr_all if c.lower() in ("const", "constant")]
    panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date", "r_dts"] + char_cols)
    panel["p"] = per(panel["date"])
    panel = panel.dropna(subset=["r_dts"])

    fo = pd.read_parquet(IN + "factors_oos.parquet")  # not needed beyond consistency
    months = sorted(pred["p"].unique())

    pan_groups = {k: v for k, v in panel.groupby("p")}
    pred_groups = {k: v for k, v in pred.groupby("p")}
    gam_groups = {k: v for k, v in gam.groupby("p")}
    tr_groups = {k: v for k, v in tr.groupby("p")}

    spread_targets, spread_rets = [], []
    tang_targets, tang_rets = [], []
    for m in months:
        # ---- spread
        g = pred_groups[m]
        e = g["expected"].values
        hi = np.quantile(e, 0.8)
        lo = np.quantile(e, 0.2)
        longm = e >= hi
        shortm = e <= lo
        w = np.zeros(len(g))
        w[longm] = 1.0 / longm.sum()
        w[shortm] -= 1.0 / shortm.sum()
        spread_targets.append(pd.Series(w, index=g["cusip"].values))
        spread_rets.append(pd.Series(g["actual"].values, index=g["cusip"].values))

        # ---- tangency
        t = tr_groups[m][FC].values
        mu = t.mean(0)
        S = np.cov(t, rowvar=False, ddof=1)
        q = np.linalg.solve(S, mu)
        q = q * (0.01 / np.sqrt(q @ S @ q))

        pg = pan_groups[m]
        gg = gam_groups[m]
        piv = gg.pivot(index="instrument", columns="factor", values="gamma")
        piv = piv[sorted(piv.columns)]
        Z = pg[char_cols].fillna(0.0).values
        G = piv.loc[char_cols].values
        D = Z @ G
        if const_name:
            D = D + piv.loc[const_name[0]].values[None, :]
        r = pg["r_dts"].values
        A = np.linalg.solve(D.T @ D, q)
        wt = D @ A  # H' q
        tang_targets.append(pd.Series(wt, index=pg["cusip"].values))
        tang_rets.append(pd.Series(r, index=pg["cusip"].values))

    def run(targets, rets, gamma):
        gross, raw, turn = [], [], []
        prev = None
        for tgt, ret in zip(targets, rets):
            if prev is None:
                v = tgt.copy()
                raw.append(np.nan)
                turn.append(np.nan)
            else:
                pv = prev.reindex(tgt.index).fillna(0.0)
                v = (1 - gamma) * tgt + gamma * pv
                rw = v.sub(prev, fill_value=0.0).abs().sum()
                raw.append(rw)
                turn.append(rw / prev.abs().sum())
            gross.append(float((v * ret.reindex(v.index)).sum()))
            prev = v
        gross = np.array(gross)
        raw = np.array(raw)
        net = gross - COST * raw
        return gross, net, raw, np.array(turn)

    rows = []
    monthly = {}
    for name, (T, R) in {"spread": (spread_targets, spread_rets),
                         "tangency": (tang_targets, tang_rets)}.items():
        for g in GAMMAS:
            gross, net, raw, turn = run(T, R, g)
            rows.append({"portfolio": name, "gamma": g,
                         "gross_sharpe": sharpe(gross),
                         "net_sharpe": sharpe(net),
                         "turnover": float(np.nanmean(turn))})
            if g == 0.0:
                monthly[name] = (gross, net, raw)

    idx = pd.PeriodIndex(months, freq="M").to_timestamp(how="end").normalize()
    out = pd.DataFrame({
        "month": idx.strftime("%Y-%m-%d"),
        "ls_gross": monthly["spread"][0],
        "ls_net_19bp_scaled_weights": monthly["spread"][1],
        "ls_turnover_raw_scaled_weights": monthly["spread"][2],
        "tangency_gross": monthly["tangency"][0],
        "tangency_net_19bp_scaled_weights": monthly["tangency"][1],
    })
    out.to_csv(OUT + "monthly.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)


main()
