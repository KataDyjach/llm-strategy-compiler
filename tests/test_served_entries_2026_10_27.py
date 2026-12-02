"""Every place that tells the model, or a blind checker, which characteristic entries
exist must agree with what get_characteristic actually returns.
1. get_characteristic returns an entry for every one of the contract's rows (Oracle 1).
2. No model-visible text (the level task texts, the level and L1 schema notes, the served strategy) says an entry is missing.
3. The blind bundle tool's entry_names covers every name get_characteristic answers."""
import importlib
import json
import os
import re
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
NO_ENTRY = re.compile(r"no (characteristic )?entry of (its|their) own|ha(s|ve) no entry", re.I)


def _server():
    os.environ.update({"STAGE2_TASK": "levels", "STAGE2_ORACLE": "oracle_1", "STAGE2_SOURCE": "ledger"})
    import llm_pipeline.stage2_codegen.spec_server.server as srv
    return importlib.reload(srv)


def test_every_contract_row_has_an_entry():
    srv = _server()
    for r, (name, *_x) in srv.CONTRACT.items():
        e = srv.get_characteristic(name, "oracle_1")
        assert "error" not in e and e.get("pipeline_lag") is not None, (r, name, e)


def test_no_text_says_an_entry_is_missing():
    from llm_pipeline.stage2_codegen.levels import CONTRACT
    texts = {f"levels.py {lv}": json.dumps(c, ensure_ascii=False) for lv, c in CONTRACT.items()}
    for p in [ROOT / "data/stage2_levels/oracle_1/schema.json", ROOT / "data/stage2_l1/schema.json",
              ROOT / "reference_pipeline/strategy_served.json"]:
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            texts[str(p.relative_to(ROOT))] = json.dumps({k: d[k] for k in ("strategy", "characteristics") if k in d} or d, ensure_ascii=False)
    hits = {k: NO_ENTRY.findall(v) for k, v in texts.items() if NO_ENTRY.search(v)}
    assert not hits, hits


def test_tool_descriptions_name_every_readable_entry():
    """The tool descriptions the model reads must not limit the entries readable by name to some of the served rows."""
    srv = _server()
    doc = srv.list_characteristics.__doc__ or ""
    assert "entries of Spread and Duration can still be read" not in doc, doc
    assert "their entries can still be read by name with get_characteristic" in doc, doc


def test_bundle_names_cover_every_entry():
    srv = _server()
    import blind_levels_2026_10_25 as bl
    names = set(bl.entry_names(srv, "oracle_1"))
    answered = {n for n in [srv.CONTRACT[r][0] for r in srv.CONTRACT] + list(srv.SERVED_BY_NAME)
                if "error" not in srv.get_characteristic(n, "oracle_1")}
    assert answered <= names, sorted(answered - names)
