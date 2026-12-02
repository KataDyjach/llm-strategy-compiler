"""The check of whether months after the sample period change values inside it (tools/truncation_frozen2_2026_11_16.py).
Without Docker: every input file of every generated row has a cut rule, and nothing is written into the folders of the rounds."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
T = pytest.importorskip("truncation_frozen2_2026_11_16")


def test_every_input_file_has_a_cut_rule():
    assert T.uncovered_files() == []


def test_results_are_written_outside_the_rounds():
    a = {"row": 2, "source": "frozen2_b", "round": 1}
    t = T.target(a, "2020-09-30")
    assert T.OUT in t.parents and "results/stage2/l1" not in str(t)
    src = (ROOT / "tools/truncation_frozen2_2026_11_16.py").read_text()
    assert src.count("write_text") == 2          # its own result file and its own summary
