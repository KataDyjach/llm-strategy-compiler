"""The performance-run tool reads every series of the L4 output rule (the net Sharpe ratio of the tangency portfolio is read
from the file's column, never set to None). One test for the property 'a series the L4
output rule asks for is not read', one for the value, one against the reference's own stored file."""
import inspect
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
try:
    import ipca  # noqa: F401
except ImportError:                                   # the tool only needs the package for an estimation, not for l4_statistics
    _stub = types.ModuleType("ipca")
    _stub.InstrumentedPCA = type("InstrumentedPCA", (), {})
    sys.modules["ipca"] = _stub
    _STUB = True
else:
    _STUB = False
R = pytest.importorskip("substitution_runner_2026_10_25")
if _STUB:                                             # other tests must still see that the package is absent
    sys.modules.pop("ipca", None)
from llm_pipeline.stage2_codegen import levels          # noqa: E402
from reference_pipeline import utils as U               # noqa: E402


def test_every_series_of_the_l4_output_rule_is_read():
    src = inspect.getsource(R.l4_statistics)
    for name in levels.L4_SERIES:
        assert f'"{name}"' in src, f"l4_statistics does not read {name}"
    assert "tangency_net_sharpe" not in R.L4_NOT_COMPUTABLE


def _frame(n=24, seed=3):
    rng = np.random.default_rng(seed)
    g = rng.normal(0.01, 0.02, n); t = rng.normal(0.01, 0.01, n)
    return pd.DataFrame({"month": pd.period_range("2010-01", periods=n, freq="M").astype(str), "ls_gross": g,
                         "ls_net_19bp_scaled_weights": np.r_[g[:-1] - 0.002, np.nan], "ls_turnover_raw_scaled_weights": np.r_[np.full(n - 1, 1.2), np.nan],
                         "tangency_gross": t, "tangency_net_19bp_scaled_weights": np.r_[t[:-1] - 0.003, np.nan]})


def test_tangency_net_value_and_missing_column():
    m = _frame()
    out = R.l4_statistics(m)
    tg = m["tangency_gross"].to_numpy(); tn = m["tangency_net_19bp_scaled_weights"].to_numpy(); k = np.isfinite(tn)
    assert out["tangency_net_sharpe"] == pytest.approx(U.annualised_net_sharpe(tn[k], tg[k]), abs=1e-12)
    assert R.l4_statistics(m.drop(columns=["tangency_net_19bp_scaled_weights"]))["tangency_net_sharpe"] is None


def test_reference_file_gives_the_reference_value():
    files = sorted((ROOT / "results/stage2/substitution").glob("oracle_1_validate_identity_*/L3/monthly_full_precision.parquet"))
    ref = ROOT / "results/reference_run_full.json"
    if not files or not ref.exists():
        pytest.skip("no stored identity run")
    out = R.l4_statistics(pd.read_parquet(files[-1]))
    assert out["tangency_net_sharpe"] == pytest.approx(json.loads(ref.read_text())["tangency_net_sharpe_scaled_weights"], abs=1e-10)
