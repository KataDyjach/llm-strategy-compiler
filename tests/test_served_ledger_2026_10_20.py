"""The served copy of the resolution layer (reference_pipeline/strategy_served.json), read by the stage-two server, must be
generated from the resolution layer as it is on disk now and must hold nothing the generator may not see. Regenerate after every
edit of the resolution layer:
    python3 tools/make_served_ledger_2026_10_20.py
"""
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "reference_pipeline" / "strategy_resolution.json"
SERVED = ROOT / "reference_pipeline" / "strategy_served.json"
SPEC_KEYS = {"row", "definition", "formula", "formula_wrds", "window", "frequency_and_lag", "source_data", "provenance", "pipeline_lag", "decisions"}
DATED = re.compile(r"\d{4}[-_]\d{2}[-_]\d{2}|_20\d\d$")
HISTORY_KEYS = {"implemented_at", "open_decision", "status", "build_status", "retired", "notes", "note", "build_gap", "measured", "evidence"}


def _plain(entry):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ms", ROOT / "tools" / "make_served_ledger_2026_10_20.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.plain_provenance(entry)


@pytest.fixture(scope="module")
def both():
    full_text = FULL.read_text(encoding="utf-8")
    return json.loads(full_text), json.loads(SERVED.read_text(encoding="utf-8")), hashlib.sha256(full_text.encode()).hexdigest()


def test_served_copy_is_generated_from_the_current_ledger(both):
    _, served, full_sha = both
    assert served["_meta"]["full_ledger_sha256"] == full_sha, "the ledger changed after the served copy was generated; run python3 tools/make_served_ledger_2026_10_20.py"


def test_characteristics_hold_spec_fields_only(both):
    full, served, _ = both
    assert set(served["characteristics"]) == set(full["characteristics"])
    for name, row in served["characteristics"].items():
        extra = set(row) - SPEC_KEYS
        assert not extra, f"{name}: {extra}"
        # the served copy writes the provenance codes in words (make_served_ledger plain_provenance)
        assert row == _plain({k: full["characteristics"][name]["spec"][k] for k in row})


def walk(o, path, found):
    if isinstance(o, dict):
        for k, v in o.items():
            if DATED.search(k) or k in HISTORY_KEYS:
                found.append(f"{path}/{k}")
            walk(v, f"{path}/{k}", found)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, f"{path}[{i}]", found)


def test_strategy_blocks_hold_no_history_keys(both):
    _, served, _ = both
    found = []
    walk(served["strategy"], "strategy", found)
    assert not found, found


def test_served_file_holds_only_what_the_server_reads(both):
    """The server reads characteristics and strategy only (server.py lines 50 to 51)."""
    _, served, _ = both
    assert set(served) == {"_meta", "characteristics", "strategy"}
