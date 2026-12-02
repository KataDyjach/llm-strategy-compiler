"""The spending limit of the further Sharpe-only repetitions leaves room for the guard's reserve."""
from decimal import Decimal
from pathlib import Path
import re

import pytest

from . import calls, followon, recoverable_live, recovery, sharpe_only_runs as S

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools" / "run_stage3_sharpe_only_reps_2026_12_01.sh"
HIGHEST_SPEND = Decimal("1.362")   # per portfolio, Sharpe-only Claude, repetitions 1 to 6 (RESEARCH_LOG.md, 1 Dec 16:30)
RESERVE = Decimal("0.27")          # one pending reply (calls.py, the reserve before each request)


def test_guard_in_use_is_the_one_that_reads_an_extension():
    assert calls.PilotCalls is S._Calls and followon.call_module.PilotCalls is S._Calls


def test_limits_in_the_batch_script_cover_spending_plus_reserve():
    text = SCRIPT.read_text()
    default = Decimal(re.search(r"^\s*limit=([0-9.]+)$", text, re.M).group(1))
    assert default / len(followon.STRATEGIES) >= HIGHEST_SPEND + RESERVE
    assert "--max-usd 3 " not in text


def test_extension_is_recorded_once_and_added_to_the_frozen_limit(tmp_path):
    folder = tmp_path / recoverable_live.LIVE_ARCHIVE / "rep_007" / "llm"
    (folder / "spread").mkdir(parents=True)
    recovery.record(folder / "repetition_07_freeze.json", {"accounting_ceiling_usd": 3.0})
    assert S._Calls(folder / "spread", None, 1.5).ceiling == Decimal("1.5")
    assert S.extend_ceiling(tmp_path, 7, "llm", "0.25") == Decimal("1.75")
    assert S._Calls(folder / "spread", None, 1.5).ceiling >= HIGHEST_SPEND + RESERVE
    assert S.extend_ceiling(tmp_path, 7, "llm", "0.25") == Decimal("1.75")
    with pytest.raises(RuntimeError):
        S.extend_ceiling(tmp_path, 7, "llm", "0.3")
    for refused in ("0", "0.9"):
        with pytest.raises(SystemExit):
            S.extend_ceiling(tmp_path, 7, "llm", refused)
    with pytest.raises(SystemExit):
        S.extend_ceiling(tmp_path, 6, "llm", "0.25")
