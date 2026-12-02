"""The series the L4 task asks for (levels.L4_SERIES) and the series the grader compares month by month
(grader_levels.L4_SERIES) must agree; turnover is graded as its mean only."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import grader_levels, levels  # noqa: E402


def test_grader_compares_every_series_the_task_asks_for():
    assert set(grader_levels.L4_SERIES) | {"ls_turnover_raw_scaled_weights"} == set(levels.L4_SERIES)


def test_l3_grade_reports_all_eight_table4_statistics():
    """The L3 grade carries KPP Table IV's eight statistics; tools/check_l3stats_2026_10_26.py checks the
    values against the oracle's own results."""
    assert len(grader_levels.STATS) * 2 == 8 and "rel_pricing_error" in grader_levels.STATS


def test_l3_table9_importance_identity_and_rotation():
    """The same Gamma passes, a rotated Gamma passes (row norms unchanged), a changed one fails."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(1)
    G = rng.normal(size=(4, 2))
    R = np.array([[0.6, -0.8], [0.8, 0.6]])
    df = lambda M: pd.DataFrame([{"instrument": f"c{i}", "factor": k + 1, "gamma": M[i, k]} for i in range(4) for k in range(2)])
    fit = pd.DataFrame({"cusip": ["A"], "date": ["2010-01-31"], "fitted": [0.1], "actual": [0.1]})
    ok = grader_levels.grade_l3(fit, fit, in_sample_gammas=df(G @ R), in_sample_gammas_ref=df(G))
    assert not any("Table IX" in f for f in ok["failed"])
    bad = grader_levels.grade_l3(fit, fit, in_sample_gammas=df(G * 1.1), in_sample_gammas_ref=df(G))
    assert any("Table IX" in f for f in bad["failed"])
