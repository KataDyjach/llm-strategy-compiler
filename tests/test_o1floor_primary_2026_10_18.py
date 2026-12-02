"""Both oracles' row 26 is OAS (or their spread) / (0.05 + N(-DD)), so that row 26 does not rank like D2D. Every place that builds the row 26
a primary run uses carries the same 0.05 floor: Oracle 1 through pipeline.spread_to_d2d_floor (the default of
--spread-to-d2d), Oracle 2 through build_o2_row14.py (spr_d2d_kp_o2). The no-floor ratio of build_derived_spread_chars.py stays
the built input and the comparison run (--spread-to-d2d kpp, suffix _s2dkpp)."""
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import pipeline as P  # noqa: E402


def test_oracle1_default_is_the_floor():
    assert inspect.signature(P.main).parameters["s2d_version"].default == "floor"
    src = (ROOT / "reference_pipeline/pipeline.py").read_text()
    assert '"--spread-to-d2d", choices=list(SPREAD_TO_D2D), default="floor",' in src
    assert '("_s2dkpp" if s2d_version == "kpp" else "")' in src and '"_s2dfloor"' not in src
    assert 'elif s2d_version == "floor" and kp2022_s2d != "theirs":' in src
    assert P.S2D_FLOOR == 0.05


def test_oracle2_row26_has_the_same_floor():
    s = (ROOT / "reference_pipeline/build_o2_row14.py").read_text()
    assert re.search(r"0\.05\s*\+", s), "Oracle 2's row 26 lost its 0.05 floor"
