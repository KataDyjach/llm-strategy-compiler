"""Graders of L2 to L5: the oracle's own file graded against itself is equivalent (identity); a perturbed copy fails
(the element rule, the row set, the Sharpe tolerance); a change below the element rule passes."""
import numpy as np
import pandas as pd

from llm_pipeline.stage2_codegen import grader_levels as gl


def _panel(n=500, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"cusip": [f"B{i:08d}" for i in range(n)], "date": pd.Timestamp("2010-01-31")})
    d["x1"], d["x2"], d["r_dts"] = rng.uniform(-0.5, 0.5, n), rng.uniform(-0.5, 0.5, n), rng.normal(0, 0.01, n)
    return d


def test_l2_identity_and_failures():
    o = _panel()
    assert gl.grade_l2(o.copy(), o)["outcome"] == "equivalent"
    tiny = o.copy()
    tiny["x1"] = tiny["x1"] * (1 + 1e-7)
    assert gl.grade_l2(tiny, o)["outcome"] == "equivalent"
    bad = o.copy()
    bad.loc[:9, "x1"] += 0.1                      # 10 of 500 = 2 percent differ
    assert gl.grade_l2(bad, o)["outcome"] == "ran_but_wrong"
    assert gl.grade_l2(o.iloc[1:], o)["missing_rows"] == 1


def _fit(n=400, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"cusip": np.repeat([f"B{i:03d}" for i in range(40)], 10),
                      "date": np.tile(pd.date_range("2010-01-31", periods=10, freq="ME"), 40)})
    d["actual"] = rng.normal(0, 0.02, n)
    d["fitted"] = d["actual"] * 0.5 + rng.normal(0, 0.005, n)
    return d


def test_l3_identity_and_failure():
    o = _fit()
    assert gl.grade_l3(o.copy(), o)["outcome"] == "equivalent"
    bad = o.copy()
    bad["fitted"] = bad["fitted"] * 1.2
    assert gl.grade_l3(bad, o)["outcome"] == "ran_but_wrong"


def _monthly(seed=2):
    rng = np.random.default_rng(seed)
    m = pd.DataFrame({"month": pd.date_range("2006-08-31", periods=170, freq="ME").strftime("%Y-%m-%d")})
    m["ls_gross"] = rng.normal(0.006, 0.02, 170)
    m["ls_turnover_raw_scaled_weights"] = rng.uniform(1, 2, 170)
    m["ls_net_19bp_scaled_weights"] = m["ls_gross"] - m["ls_turnover_raw_scaled_weights"] * 18.9e-4
    m["tangency_gross"] = rng.normal(0.004, 0.01, 170)
    m["tangency_net_19bp_scaled_weights"] = m["tangency_gross"] - rng.uniform(1, 2, 170) * 18.9e-4   # graded series
    return m


def test_l4_identity_and_failure():
    o = _monthly()
    assert gl.grade_l4(o.copy(), o)["outcome"] == "equivalent"
    bad = o.copy()
    bad.loc[5, "ls_gross"] += 0.01
    g = gl.grade_l4(bad, o)
    assert g["outcome"] == "ran_but_wrong" and any("ls_gross" in f for f in g["failed"])


def test_l3_gamma_procrustes_aligns_by_name_and_rotation():
    rng = np.random.default_rng(4)
    inst = [f"c{i}" for i in range(6)] + ["const"]
    rows = []
    for m in ("2006-08", "2006-09"):
        G = rng.normal(size=(7, 3))
        for i, n in enumerate(inst):
            for k in range(3):
                rows.append((m, n, k + 1, G[i, k]))
    o = pd.DataFrame(rows, columns=["refit_month", "instrument", "factor", "gamma"])
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))          # a rotation with a sign flip possible
    g = []
    for m, grp in o.groupby("refit_month"):
        G = grp.pivot(index="instrument", columns="factor", values="gamma")
        Gr = G.to_numpy() @ q.T
        for n in G.index[::-1]:                            # rows in another order: aligned by name
            j = list(G.index).index(n)
            for k in range(3):
                g.append((m, n, k + 1, Gr[j, k]))
    g = pd.DataFrame(g, columns=["refit_month", "instrument", "factor", "gamma"])
    assert gl.gamma_procrustes(g, o)["max_distance"] < 1e-10
    g2 = g.copy()
    g2.loc[0, "gamma"] += 0.5
    assert gl.gamma_procrustes(g2, o)["max_distance"] > 1e-4
