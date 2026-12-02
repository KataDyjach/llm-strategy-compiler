"""--char-filter-file restricts the model to the characteristics a
JSON from tools/char_filter_2026_11_02.py lists (KPP footnote 24 recomputed on our panel)."""
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import pipeline  # noqa: E402


def _json(tmp_path, cols):
    p = tmp_path / "f.json"
    p.write_text(json.dumps({"columns": cols}))
    return str(p)


def test_columns_kept_in_chars_order_and_only_built_ones(tmp_path):
    want = ["oas", "spread_dur", "coupon"]
    got = pipeline.char_filter_columns(_json(tmp_path, want))
    assert set(got) == set(want) and got == [c for c in pipeline.CHARS if c in want]
    with pytest.raises(SystemExit):
        pipeline.char_filter_columns(_json(tmp_path, ["spread_dur", "not_a_column"]))
    with pytest.raises(SystemExit):
        pipeline.char_filter_columns(_json(tmp_path, ["oas", "coupon"]))          # Duration must survive its own filter


def test_switch_is_wired_and_excludes_slow_ipca():
    src = inspect.getsource(pipeline.main)
    assert "char_filter_file" in inspect.signature(pipeline.main).parameters
    assert 'raise SystemExit("--slow-ipca (KPP\'s nineteen) and --char-filter-file' in src
    assert 'f"_cf{len(chars)}" if char_filter_file else ""' in src
    cli = inspect.getsource(pipeline)
    assert '"--char-filter-file", default=None' in cli and "char_filter_file=args.char_filter_file" in cli


def test_todays_filter_file_is_readable():
    for f in sorted((ROOT / "data/_build").glob("char_filter_2026-11-02_*.json")):
        cols = pipeline.char_filter_columns(str(f))
        assert "spread_dur" in cols and 1 < len(cols) < 29
