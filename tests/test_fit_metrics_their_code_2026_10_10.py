"""kpp_metrics.fit_metrics_their_code follows KPP's r2_ts.m and r2_cs.m (assets with more than min_t
observations, weighted by observations; months with more than min_n bonds, weighted by bonds)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_pipeline"))
import kpp_metrics  # noqa: E402


def test_short_assets_are_dropped_and_weights_are_counts():
    # asset A: 4 months, perfect fit; asset B: 2 months, zero fit; min_t = 3 keeps only A
    a = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 1.0])
    f = np.array([1.0, 2.0, 1.0, 2.0, 0.0, 0.0])
    i = np.array(["A", "A", "A", "A", "B", "B"])
    t = np.array([1, 2, 3, 4, 1, 2])
    m = kpp_metrics.fit_metrics_their_code(a, f, i, t, min_t=3, min_n=0)
    assert np.isclose(m["ts_r2"], 100.0) and m["assets_kept"] == 1
    # month 1: SSE 1, SS 2 -> 0.5; month 2: SSE 1, SS 5 -> 0.8; months 3, 4: 1; weights 2, 2, 1, 1
    assert np.isclose(m["cs_r2"], 100.0 * (0.5 * 2 + 0.8 * 2 + 1 + 1) / 6)
    # the paper's version keeps B (R2_B = 0) and averages months equally
    p = kpp_metrics.fit_metrics(a, f, i, t)
    assert np.isclose(p["ts_r2"], 100.0 * 4 / 6) and np.isclose(p["cs_r2"], 100.0 * (0.5 + 0.8 + 1 + 1) / 4)
