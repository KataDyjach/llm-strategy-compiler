"""
The comparison run --spread-objects panel_all puts OSBAP's
modified duration and yield spread in place of the spread duration and the option-adjusted spread everywhere,
for that run only. Small synthetic frames and the source; no data file is read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))

import pipeline as P  # noqa: E402
from scipy.stats import norm  # noqa: E402

SRC = (ROOT / "reference_pipeline" / "pipeline.py").read_text(encoding="utf-8")


def _frame():
    dates = pd.date_range("2010-01-31", periods=8, freq=pd.offsets.MonthEnd())   # works on every pandas version
    rows = []
    for b, base in (("A", 0.010), ("B", 0.030)):
        for i, d in enumerate(dates):
            cs = base + 0.001 * i
            rows.append({"cusip": b, "date": d, "md_dur": 4.0 + i, "cs": cs, "spread_dur": 9.9, "oas": 0.5,
                         "mom6_spread": 7.7, "spread_to_d2d": 8.8, "d2d": 2.0})
    return pd.DataFrame(rows)


def test_default_objects_are_unchanged():
    assert P.SPREAD_OBJECTS["kpp"] == {"dur": "spread_dur", "spread": "oas"}
    assert P.SPREAD_OBJECTS["panel_all"] == {"dur": "md_dur", "spread": "cs"}


def test_rows_6_18_25_26_take_the_panel_objects():
    df = P.substitute_panel_objects_everywhere(_frame())
    assert np.allclose(df["spread_dur"], df["md_dur"]) and np.allclose(df["oas"], df["cs"])
    a = df[df.cusip == "A"].reset_index(drop=True)
    # month 7 (index 6) has a value six months earlier (index 0); months 1 to 6 do not
    assert a.loc[:5, "mom6_spread"].isna().all()
    assert np.isclose(a.loc[6, "mom6_spread"], np.log(a.loc[0, "cs"]) - np.log(a.loc[6, "cs"]))
    # Spread-to-D2D: sign(cs) log(1 + cs / N(-DD)), the builder's form
    exp = np.log1p(a.loc[3, "cs"] / norm.cdf(-2.0))
    assert np.isclose(a.loc[3, "spread_to_d2d"], exp)


def test_panel_all_cannot_be_combined_with_microstructure():
    with pytest.raises(SystemExit):
        P.main(spread_objects="panel_all", microstructure="unadjusted_bgn")


def test_the_substitution_runs_only_under_panel_all_and_before_the_lag():
    i_call = SRC.index('    if spread_objects == "panel_all":\n        df = substitute_panel_objects_everywhere(df)')
    i_lag = SRC.index("# Stage 1b: LAG EVERY SIGNAL BY ONE CALENDAR MONTH")
    assert i_call < i_lag
    assert SRC.count("substitute_panel_objects_everywhere(df)") == 1
    assert '+ ("" if spread_objects == "kpp" else f"_{spread_objects}"))' in SRC


def test_same_sample_run_has_its_own_results_file():
    """--slow-ipca --same-sample must not overwrite the --slow-ipca results file."""
    assert '+ ("_same" if same_sample else "")' in SRC


def test_bootstrap_results_go_into_the_results_file():
    assert '"bootstrap": _boot_out,' in SRC
    i_none = SRC.index("_boot_out = None")
    i_if = SRC.index("    if RUN_BOOTSTRAP:")
    assert i_none < i_if
