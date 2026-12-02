import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189
GAMMAS = [round(0.1 * k, 1) for k in range(10)]


def norm_date(s):
    return pd.to_datetime(s).astype("datetime64[ns]").dt.normalize()


def month_end(s):
    return (pd.to_datetime(s) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")


def main():
    pred = pd.read_parquet(IN + "oos_predictions.parquet",
                           columns=["cusip", "date", "actual", "expected"])
    pred["date"] = norm_date(pred["date"])
    pred = pred.dropna(subset=["expected", "actual"])

    fo = pd.read_parquet(IN + "factors_oos.parquet")
    fo["date"] = norm_date(fo["date"])
    fcols = ["f1", "f2", "f3", "f4", "f5"]

    tf = pd.read_parquet(IN + "train_factors.parquet")
    tf["date"] = norm_date(tf["date"])

    gm = pd.read_parquet(IN + "gammas.parquet")
    gm["date"] = month_end(gm["refit_month"].astype(str))
    inst_all = list(pd.unique(gm["instrument"]))
    chars = [c for c in inst_all if c.lower() not in ("const", "constant")]
    const_name = [c for c in inst_all if c.lower() in ("const", "constant")]

    panel = pd.read_parquet(IN + "prepared_panel.parquet",
                            columns=["cusip", "date"] + chars)
    panel["date"] = norm_date(panel["date"])

    dates = sorted(set(fo["date"]) & set(pred["date"]) & set(gm["date"]))

    pred_g = {d: g for d, g in pred.groupby("date")}
    panel_g = {d: g for d, g in panel.groupby("date")}
    tf_g = {d: g for d, g in tf.groupby("date")}
    gm_g = {d: g for d, g in gm.groupby("date")}

    spread_books = []   # list of (Series weights, Series returns)
    tang_books = []

    for d in dates:
        p = pred_g[d]
        pz = panel_g[d]
        m = p.merge(pz, on=["cusip", "date"], how="left")
        m = m.drop_duplicates("cusip").reset_index(drop=True)
        cus = m["cusip"].values
        r = pd.Series(m["actual"].values, index=cus)
        exp = m["expected"].values

        # spread weights
        hi = np.quantile(exp, 0.8)
        lo = np.quantile(exp, 0.2)
        longm = exp >= hi
        shortm = exp <= lo
        w = np.zeros(len(m))
        if longm.sum() > 0:
            w[longm] = 1.0 / longm.sum()
        if shortm.sum() > 0:
            w[shortm] -= 1.0 / shortm.sum()
        spread_books.append((pd.Series(w, index=cus), r))

        # tangency
        g = gm_g[d]
        piv = g.pivot(index="instrument", columns="factor", values="gamma")
        piv = piv.sort_index(axis=1)
        order = chars + const_name
        G = piv.loc[order].values  # (30, 5)
        Zc = m[chars].fillna(0.0).values
        Z = np.column_stack([Zc, np.ones(len(m))]) if const_name else Zc
        B = Z @ G
        t = tf_g[d][fcols].dropna()
        mu = t.mean().values
        S = np.cov(t.values, rowvar=False)
        q = np.linalg.solve(S, mu)
        vol = np.sqrt(q @ S @ q)
        q = q * 0.01 / vol
        BtB = B.T @ B
        wt = B @ np.linalg.solve(BtB, q)
        tang_books.append((pd.Series(wt, index=cus), r))

    def run(books, gamma):
        gross, raw, turn = [], [], []
        prev = None
        for tw, r in books:
            if prev is None:
                ws = tw.copy()
            else:
                idx = tw.index.union(prev.index)
                ws = (1 - gamma) * tw.reindex(idx).fillna(0.0) + \
                    gamma * prev.reindex(idx).fillna(0.0)
            gross.append(float((ws * r.reindex(ws.index).fillna(0.0)).sum()))
            if prev is None:
                raw.append(np.nan)
                turn.append(np.nan)
            else:
                idx = ws.index.union(prev.index)
                rw = float((ws.reindex(idx).fillna(0.0) -
                            prev.reindex(idx).fillna(0.0)).abs().sum())
                raw.append(rw)
                turn.append(rw / float(prev.abs().sum()))
            prev = ws
        gross = np.array(gross)
        raw = np.array(raw)
        net = gross - COST * raw
        return gross, net, raw, np.array(turn)

    def sharpe(x):
        x = x[~np.isnan(x)]
        return float(x.mean() / x.std(ddof=1) * np.sqrt(12))

    rows = []
    monthly = {}
    for name, books in (("spread", spread_books), ("tangency", tang_books)):
        for gma in GAMMAS:
            gross, net, raw, turn = run(books, gma)
            rows.append({"portfolio": name, "gamma": gma,
                         "gross_sharpe": sharpe(gross),
                         "net_sharpe": sharpe(net),
                         "turnover": float(np.nanmean(turn))})
            if gma == 0.0:
                monthly[name] = (gross, net, raw)

    mon = pd.DataFrame({
        "month": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates],
        "ls_gross": monthly["spread"][0],
        "ls_net_19bp_scaled_weights": monthly["spread"][1],
        "ls_turnover_raw_scaled_weights": monthly["spread"][2],
        "tangency_gross": monthly["tangency"][0],
        "tangency_net_19bp_scaled_weights": monthly["tangency"][1],
    })
    mon.to_csv(OUT + "monthly.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)


main()
