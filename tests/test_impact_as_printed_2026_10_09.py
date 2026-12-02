"""The bootstrap reports Impact as
sqrt(mean of the squared row) = W / sqrt(K), as KPP's and Kelly and Pruitt's tables print it (Table_9.m line 47)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_reports_impact_beside_w():
    src = (ROOT / "reference_pipeline/pipeline.py").read_text(encoding="utf-8")
    assert '"impact": float(_wv / np.sqrt(K))' in src
    assert "{_wv / np.sqrt(K):>9.3f}" in src


def test_impact_is_sqrt_mean_and_their_table_xi_needs_it():
    # a row of 5 numbers: sqrt(mean) = sqrt(sum) / sqrt(5)
    row = np.array([0.1, -0.3, 0.2, 0.05, -0.4])
    w = np.sqrt((row ** 2).sum())
    assert np.isclose(np.sqrt((row ** 2).mean()), w / np.sqrt(5))
    log = (ROOT / "data/_build/check_kp2022_gamma_rownorms_2026-10-09.log").read_text()
    assert "largest |paper - sqrt(mean), their Gamma| 0.0044" in log
