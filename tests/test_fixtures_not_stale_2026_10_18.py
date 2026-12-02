"""A frozen fixture older than the files it was taken from tests old code. Checked here for the full formula cases: tests/formula_cases.py must not be older
than any data file tools/extract_formula_test_cases.py reads, nor than the builders of the accounting and window rows."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests" / "formula_cases.py"
SOURCES = ["data/accounting_chars.parquet", "data/monthly_window_chars.parquet", "data/derived_spread_chars.parquet",
           "data/equity_chars.parquet", "data/oas_chars.parquet", "data/bond_firm_link.parquet",
           "reference_pipeline/build_accounting_chars.py", "reference_pipeline/build_monthly_chars.py",
           "reference_pipeline/build_derived_spread_chars.py", "reference_pipeline/build_equity_chars.py"]


@pytest.mark.parametrize("rel", SOURCES)
def test_formula_cases_are_not_older_than_their_source(rel):
    src = ROOT / rel
    if not CASES.exists() or not src.exists():
        pytest.skip(f"not on disk: {CASES.name if not CASES.exists() else rel}")
    assert CASES.stat().st_mtime >= src.stat().st_mtime, (
        f"tests/formula_cases.py is older than {rel}: rerun python3 tools/extract_formula_test_cases.py")
