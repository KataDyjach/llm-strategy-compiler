"""pipeline.tangency_bond_book_costs, the bond-level net series of the Ledoit-Wolf tangency book on both cost bases, with
KPP's timing (utils.kpp_forward_costs)."""
import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import pipeline  # noqa: E402
from utils import kpp_forward_costs  # noqa: E402

TC = 0.00189


def _month(weights: dict, den: dict):
    fw = pd.DataFrame({"f1": pd.Series(weights)}, dtype=float)      # one factor: the bond weights ARE the book
    return fw, pd.Series(den, dtype=float)


def _books():
    m1 = _month({"A": 0.5, "B": 0.5}, {"A": 1.0, "B": 2.0})
    m2 = _month({"A": 0.2, "B": 0.5, "C": 0.3}, {"A": 1.0, "B": 2.0, "C": 4.0})
    m3 = _month({"A": 0.4, "C": 0.6}, {"A": 1.0, "C": 4.0})
    return [m[0] for m in (m1, m2, m3)], [m[1] for m in (m1, m2, m3)]


def test_one_factor_identity_weights_reproduce_kpp_forward_costs_on_the_book():
    fws, dens = _books()
    gross = [0.01, -0.02, 0.015]
    out = pipeline.tangency_bond_book_costs(fws, dens, [np.array([1.0])] * 3, gross, TC)
    books = [fw["f1"] for fw in fws]
    ref = kpp_forward_costs(books, gross, TC)
    assert np.allclose(out["scaled"]["net"], ref["net"], equal_nan=True)
    assert out["scaled"]["turnover_mean"] == ref["turnover_mean"]
    # month 1 to 2: |0.2 - 0.5| + |0.5 - 0.5| + |0.3 - 0| = 0.6, charged to month 1's return
    assert math.isclose(out["scaled"]["net"][0], 0.01 - 0.6 * TC)
    assert len(out["scaled"]["net"]) == 2              # the last month has no trade after it


def test_dollar_base_divides_each_bond_by_its_scale_den():
    fws, dens = _books()
    gross = [0.01, -0.02, 0.015]
    out = pipeline.tangency_bond_book_costs(fws, dens, [np.array([1.0])] * 3, gross, TC)
    # dollar positions month 1: A 0.5/1, B 0.5/2 = 0.25; month 2: A 0.2, B 0.25, C 0.075: trade = 0.3 + 0 + 0.075 = 0.375
    assert math.isclose(out["dollar"]["net"][0], 0.01 - 0.375 * TC)
    assert out["dollar"]["turnover_mean"] != out["scaled"]["turnover_mean"]


def test_factor_weights_combine_the_factor_columns():
    fw = pd.DataFrame({"f1": [1.0, 0.0], "f2": [0.0, 1.0]}, index=["A", "B"])
    den = pd.Series({"A": 1.0, "B": 1.0})
    w1, w2 = np.array([0.7, 0.3]), np.array([0.3, 0.7])
    out = pipeline.tangency_bond_book_costs([fw, fw], [den, den], [w1, w2], [0.0, 0.0], TC)
    # book 1: A 0.7, B 0.3; book 2: A 0.3, B 0.7; trade 0.8
    assert math.isclose(out["scaled"]["absdeltaw"][0], 0.8)
    assert math.isclose(out["scaled"]["net"][0], -0.8 * TC)


def test_net_sharpe_is_kpp_code_definition_and_the_wiring_exists():
    fws, dens = _books()
    gross = [0.01, -0.02, 0.015, 0.02]
    fws, dens = fws + [fws[-1]], dens + [dens[-1]]
    out = pipeline.tangency_bond_book_costs(fws, dens, [np.array([1.0])] * 4, gross, TC)
    r = out["scaled"]
    keep = np.asarray(r["keep"], dtype=bool)
    g, n = np.asarray(r["gross"], dtype=float)[keep], np.asarray(r["net"], dtype=float)[keep]
    assert math.isclose(r["net_sharpe"], math.sqrt(12) * n.mean() / g.std(ddof=1))   # mean net over std GROSS, MATLAB std
    src = inspect.getsource(pipeline)
    for key in ("tangency_net_sharpe_scaled_weights_ledoit_wolf", "tangency_net_sharpe_ledoit_wolf",
                "tangency_turnover_scaled_weights_ledoit_wolf", "tangency_turnover_ledoit_wolf",
                "tangency_net_19bp_scaled_weights_ledoit_wolf", "tan_weights_lw.append(_w_lw)"):
        assert key in src, key
    assert "tan_net_lw_scaled" in inspect.signature(pipeline.monthly_series).parameters
