"""The served file and the resolution layer hold no Oracle 2 part (Oracle 2 is not served to the model)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _keys(v)


def test_no_oracle_2_part_anywhere():
    for f in ("reference_pipeline/strategy_served.json", "reference_pipeline/strategy_resolution.json"):
        d = json.loads((ROOT / f).read_text(encoding="utf-8"))
        bad = sorted({k for k in _keys(d) if "oracle_2" in k or k == "oracles"})
        assert not bad, f"{f}: {bad}"
