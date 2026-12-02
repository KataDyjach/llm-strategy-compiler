"""tools/substitution_runner_2026_10_25.py exit_code (needs the ipca package, as the runner imports pipeline.py)."""
from pathlib import Path


def test_exit_code_follows_full_precision_check_2026_10_25():
    """L4's 8-decimal csv check may fail by the rounding; the full-precision check is the verdict."""
    import importlib.util
    import pytest
    pytest.importorskip("ipca") # the runner imports pipeline.py, which needs ipca (the project machine)
    spec = importlib.util.spec_from_file_location("sr", Path(__file__).resolve().parents[1] / "tools/substitution_runner_2026_10_25.py")
    sr = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["sr"] = sr   # Python 3.12+: a dataclass looks its module up in sys.modules
    spec.loader.exec_module(sr)
    assert sr.exit_code({"identity_check": {"passes": False}, "identity_check_full_precision": {"passes": True}}) == 0
    assert sr.exit_code({"identity_check": {"passes": True}, "identity_check_full_precision": {"passes": False}}) == 1
    assert sr.exit_code({"identity_check": {"passes": False}}) == 1
    assert sr.exit_code({"identity_check": {"passes": True}}) == 0
    assert sr.exit_code({}) == 0
