"""The hand-computed formula tests of tests/test_characteristic_formulas.py run here on eight bond-months of the smoke
build (tests/formula_cases_smoke.py, copied by FORMULA_CASES_SOURCE=smoke python3 tools/extract_formula_test_cases.py), so
the current code is tested without the full rebuild: the five annual primaries, their five quarterly comparison columns
<col>_q, and the other accounting rows (4, 8, 17, 20, 21). Row 23 needs daily returns, which the smoke cases do not carry.
The hand formulas are the same functions; only the cases differ."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from formula_cases_smoke import CASES as SMOKE      # noqa: E402
except ImportError:
    SMOKE = {}
import test_characteristic_formulas as T              # noqa: E402

TESTS = ["test_debt_to_ebitda_row_5_annual", "test_firm_total_debt_row_11_annual", "test_book_leverage_row_15_annual",
         "test_market_leverage_row_16_annual", "test_operating_leverage_row_19_annual",
         "test_debt_to_ebitda_row_5_quarterly_comparison", "test_firm_total_debt_row_11_quarterly_comparison",
         "test_book_leverage_row_15_quarterly_comparison", "test_market_leverage_row_16_quarterly_comparison",
         "test_operating_leverage_row_19_quarterly_comparison",
         "test_book_to_price_row_4", "test_earnings_to_price_row_8", "test_turnover_volatility_row_17",
         "test_profitability_row_20_nonfinancial_current_assets", "test_profitability_change_row_21"]


@pytest.mark.parametrize("name", TESTS)
@pytest.mark.parametrize("cid", sorted(SMOKE) or ["none"])
def test_hand_formula_on_todays_smoke_build(monkeypatch, name, cid):
    if not SMOKE:
        pytest.skip("run first: FORMULA_CASES_SOURCE=smoke python3 tools/extract_formula_test_cases.py")
    # smoke cases extracted before the builder's last change test old code; the full cases
    # (tests/formula_cases.py) run the same hand formulas and must be fresh (tests/test_fixtures_not_stale_2026_10_18.py).
    root = Path(__file__).resolve().parents[1]
    if (Path(__file__).with_name("formula_cases_smoke.py").stat().st_mtime
            < (root / "reference_pipeline" / "build_accounting_chars.py").stat().st_mtime):
        pytest.skip("smoke cases older than build_accounting_chars.py; superseded by the full cases")
    monkeypatch.setattr(T, "CASES", SMOKE)
    getattr(T, name)(cid)
