import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189
GRID = [round(0.1 * k, 1) for k in range(10)]


def mkey(s):
    return pd.to_datetime(s).dt.to_period("M")


def main():
    import os
    os.makedirs(OUT, exist_ok=True)

    oos = pd.read_parquet(IN + "oos_predictions.parquet",
                          columns=["cusip", "date", "actual", "expected"])
    oos["m"] = mkey(oos["date"])
    oos = oos.dropna(subset=["actual", "expected"])

    gam = pd.read_parquet(IN + "gammas.parquet")
    gam["m"] = mkey(gam["refit_month"])
    insts = list(pd.unique(gam["instrument"]))
    const_name = [i for i in insts if str(i).lower().startswith("const")][0]
    chars = [i for i in insts if i != const_name]

    panel = pd.read_parquet(IN + "prepared_panel.parquet",
                            columns=["cusip", "date"] + chars)
    panel["m"] = mkey(panel["date"])
    panel = panel.drop(columns=["date"])

    tf = pd.read_parquet(IN + "train_factors.parquet")
    tf["m"] = mkey(tf["date"])
    fc = ["f1", "f2", "f3", "f4", "f5"]

    months = sorted(oos["m"].unique())
    oos_g = {m: g for m, g in oos.groupby("m")}
    pan_g = {m: g for m, g in panel.groupby("m")}
    gam_g = {m: g for m, g in gam.groupby("m")}
    tf_g = {m: g for m, g in tf.groupby("m")}

    spread_books, tang_books, rets = [], [], []
    for m in months:
        o = oos_g[m].drop_duplicates("cusip").set_index("cusip")
        r = o["actual"]
        e = o["expected"]
        n = len(o)
        k = max(1, n // 5)
        order = np.argsort(e.values, kind="mergesort")
        short_idx = order[:k]
        long_idx = order[-k:]
        w = np.zeros(n)
        w[long_idx] = 1.0 / k
        w[short_idx] = -1.0 / k
        spread_books.append(pd.Series(w, index=o.index))

        # tangency
        t = tf_g[m].sort_values("position")[fc].values
        mu = t.mean(axis=0)
        cov = np.cov(t, rowvar=False)
        wf = np.linalg.solve(cov, mu)
        vol = np.sqrt(wf @ cov @ wf)
        q = wf * 0.01 / vol

        p = pan_g[m].drop_duplicates("cusip").set_index("cusip")
        p = p.reindex(o.index)
        Z = p[chars].fillna(0.0).values
        Z = np.column_stack([Z, np.ones(n)])
        gg = gam_g[m].pivot(index="instrument", columns="factor", values="gamma")
        gg = gg.reindex(chars + [const_name])
        G = gg.values
        D = Z @ G
        # H = (D'D)^-1 D'; target = H' q = D (D'D)^-1 q
        A = D.T @ D
        wt = D @ np.linalg.solve(A, q)
        tang_books.append(pd.Series(wt, index=o.index))
        rets.append(r)

    def run(books, g):
        gross, raw, tov = [], [], []
        prev = None
        for b, r in zip(books, rets):
            if prev is None:
                s = b.copy()
                raw.append(np.nan)
                tov.append(np.nan)
            else:
                pa = prev.reindex(b.index).fillna(0.0)
                s = (1 - g) * b + g * pa
                u = prev.index.union(s.index)
                d = np.abs(s.reindex(u).fillna(0.0).values - prev.reindex(u).fillna(0.0).values).sum()
                raw.append(d)
                tov.append(d / np.abs(prev.values).sum())
            gross.append(float((s * r.reindex(s.index)).sum()))
            prev = s
        return np.array(gross), np.array(raw), np.array(tov)

    def sharpe(x):
        x = x[~np.isnan(x)]
        return np.sqrt(12) * x.mean() / x.std(ddof=1)

    rows = []
    monthly = pd.DataFrame({"month": [m.to_timestamp(how="end").normalize().strftime("%Y-%m-%d")
                                      for m in months]})
    for name, books in [("spread", spread_books), ("tangency", tang_books)]:
        for g in GRID:
            gross, raw, tov = run(books, g)
            net = gross - COST * raw
            rows.append(dict(portfolio=name, gamma=g, gross_sharpe=sharpe(gross),
                             net_sharpe=sharpe(net), turnover=np.nanmean(tov)))
            if g == 0.0:
                if name == "spread":
                    monthly["ls_gross"] = gross
                    monthly["ls_net_19bp_scaled_weights"] = net
                    monthly["ls_turnover_raw_scaled_weights"] = raw
                else:
                    monthly["tangency_gross"] = gross
                    monthly["tangency_net_19bp_scaled_weights"] = net

    monthly.to_csv(OUT + "monthly.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)


main()
