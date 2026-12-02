"""The floor is the default, and every test that runs pipeline.main on a synthetic panel without a spread_to_d2d column
depends on how it treats such a panel. Checks:
(1) the floor leaves such a panel unchanged; (2) on a panel with the column it replaces it; (3) the real primary run applied
it (its log says 'defined on' a positive count)."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import pipeline as P  # noqa: E402


def test_floor_leaves_a_panel_without_the_column_unchanged():
    df = pd.DataFrame({"cusip": ["a"], "date": [pd.Timestamp("2010-01-31")], "oas": [0.02], "c1": [0.1]})
    out = P.substitute_spread_to_d2d_floor(df.copy())
    pd.testing.assert_frame_equal(out, df)


def test_floor_replaces_the_column_when_present():
    df = pd.DataFrame({"oas": [0.02, -0.01], "d2d": [3.0, 0.5], "spread_to_d2d": [9.0, 9.0]})
    out = P.substitute_spread_to_d2d_floor(df.copy())
    from scipy.stats import norm
    want = np.sign(df.oas) * np.log1p(np.abs(df.oas) / (0.05 + norm.cdf(-df.d2d)))
    np.testing.assert_allclose(out["spread_to_d2d"].to_numpy(), want.to_numpy(), rtol=1e-12)


def test_the_real_primary_run_applied_the_floor():
    logs = sorted((ROOT / "results").glob("run_primary_2026-10-18*.log"))
    if not logs:
        pytest.skip("no primary run log of 18 Oct on disk")
    txt = logs[-1].read_text(errors="replace")
    m = re.search(r"SPREAD-TO-D2D \(floor\).*?defined on ([\d,]+) bond-months", txt)
    assert m and int(m.group(1).replace(",", "")) > 1_000_000, "the primary run did not apply the floor"
