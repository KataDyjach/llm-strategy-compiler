"""Kelly and Pruitt's winsorised constructions use POOLED FULL-SAMPLE
bounds (reference_pipeline/build_kp2022_chars.py lines 40 to 41), a look-ahead reproduced on purpose to match their file.
They may enter only their comparison runs. pipeline.full_sample_inputs lists such inputs; pipeline.main asserts the list
is empty in a run without --kp2022-constructions and --clip-return, and records it in every results file."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import pipeline as P  # noqa: E402


def test_full_sample_inputs_lists_kp2022_columns_and_the_clipped_return():
    subs = {"mom6_m": ("kp2022_chars.parquet", "mom6_kp_w005"), "bp": ("jkp_firm_chars.parquet", "jf_bp")}
    assert P.full_sample_inputs(subs, "none") == ["mom6_m"]
    assert P.full_sample_inputs({}, "w005") == ["return rx_w005"]
    assert P.full_sample_inputs({"bp": ("jkp_firm_chars.parquet", "jf_bp")}, "none") == []


def test_the_check_fires_in_a_primary_run_and_reads_the_manifest():
    with pytest.raises(AssertionError):
        P.check_full_sample_inputs({}, "none", {"kp2022_chars.parquet": ["mom6_kp_w005"]}, "none")
    with pytest.raises(AssertionError):
        P.check_full_sample_inputs({"mom6_m": ("kp2022_chars.parquet", "mom6_kp_w005")}, "none", {}, "none")
    assert P.check_full_sample_inputs({"mom6_m": ("kp2022_chars.parquet", "x")}, "none", {}, "w005") == ["mom6_m"]
    assert P.check_full_sample_inputs({}, "none", P.CHAR_FILES, "none") == []      # today's manifest


def test_the_primary_run_has_no_input_with_full_sample_bounds():
    prim = ROOT / "results/reference_run_full.json"
    if not prim.exists():
        pytest.skip("no primary run yet")
    r = json.loads(prim.read_text())
    if "full_sample_inputs" not in r:
        pytest.skip("the primary run predates 17 Oct 2026; the chain's rerun records it")
    assert r["full_sample_inputs"] == [], r["full_sample_inputs"]
