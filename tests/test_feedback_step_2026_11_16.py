"""The report and one revision (tools/feedback_step_2026_11_16.py). Without a model call and without Docker: who
gets a report in round 1, the report holds counts only and the confirmed wording, the counts agree with the recount, and
nothing is written into the folders of the rounds."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
FB = pytest.importorskip("feedback_step_2026_11_16")
if not (FB.RC.OUT / "summary_rounds_1.json").exists():
    pytest.skip("round 1 not recounted", allow_module_level=True)


def test_who_gets_a_report_in_round_one():
    got = sorted((c["source"][-1], c["row"]) for c in FB.candidates([1], ["frozen2_a", "frozen2_b"]))
    assert got == [("a", r) for r in (7, 8, 10, 11, 12, 13, 15, 16, 17, 21, 22, 23, 24, 26, 29)]


def test_report_wording_and_counts():
    pk = FB.RC.sample_keys()
    c = [x for x in FB.candidates([1], ["frozen2_a"]) if x["row"] == 21][0]
    s = FB.sample_stats(c["dir"] / "output/result.parquet", 21, pk)
    rc = json.loads((FB.RC.OUT / "round1_frozen2_a_row21.json").read_text())
    assert (s["N"], s["n"], s["b"]) == (rc["sample_n"], rc["sample_differ"], rc["sample_only_reference"]) == (385358, 74195, 74195)
    assert s["a"] + s["b"] + s["program_only"] == s["n"]
    t = FB.report_text(s)
    assert t.startswith("Your result does not match the reference on the bond-months the study uses. Of 385,358 such bond-months, 74,195 differ:")
    assert t.endswith("write TEXT GAP and name what is missing, then give your corrected program.")
    assert not re.search(r"[A-Z0-9]{9}", t.replace("TEXT GAP", ""))          # no bond identifier
    assert not re.search("[–—]", t)


def test_writes_only_under_its_own_folder():
    c = {"row": 21, "source": "frozen2_a", "round": 1}
    assert FB.OUT in FB.target(c).parents and "results/stage2/l1" not in str(FB.target(c))
