"""pipeline.spread_to_d2d_floor against a hand computation, and the
property shared with Kelly and Pruitt's column (data/o2_row14.parquet spr_d2d_kp, oas / (0.05 + N(-d2d))): the same
order within a month. Run: python3 -m pytest tests/test_o1floor_2026_10_16.py -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_pipeline"))
import pipeline as P  # noqa: E402


def _phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def test_floor_formula_by_hand():
    df = pd.DataFrame({"cusip": list("abcde"), "date": pd.Timestamp("2010-01-31"),
                       "oas": [0.012, 0.03, -0.001, 0.05, np.nan], "d2d": [8.0, 1.5, 3.0, -0.5, 2.0]})
    got = P.spread_to_d2d_floor(df)
    for i in range(4):
        o, dd = df.oas[i], df.d2d[i]
        want = math.copysign(math.log1p(abs(o) / (0.05 + _phi(-dd))), o)
        assert abs(got[i] - want) < 1e-12
    assert np.isnan(got[4])


def test_floor_ranks_like_kelly_pruitt_ratio():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"cusip": [f"b{i}" for i in range(500)], "date": pd.Timestamp("2012-06-30"),
                       "oas": rng.uniform(0.002, 0.08, 500), "d2d": rng.normal(4, 3, 500)})
    got = pd.Series(P.spread_to_d2d_floor(df)).rank()
    from scipy.stats import norm
    kp = pd.Series(df.oas / (0.05 + norm.cdf(-df.d2d))).rank()
    assert (got == kp).all()


def test_floor_is_a_choice_of_the_switch():
    assert "floor" in P.SPREAD_TO_D2D and P.S2D_FLOOR == 0.05
