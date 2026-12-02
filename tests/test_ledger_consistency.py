"""The resolution layer must agree with itself and with the code it describes.

Each test is a mechanical check against one kind of drift: documents that
describe as settled what the resolution layer records as open, constructions that
are not built, or a pairing the code does not implement.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "reference_pipeline" / "strategy_resolution.json"
MANIFEST = ROOT / "reference_pipeline" / "characteristic_manifest.json"


@pytest.fixture(scope="module")
def ledger():
    """The register, the decision records and the supervisor texts are kept outside the resolution layer; the checks of how
    they agree read them from their own files (.private/ exists only on the project machine)."""
    priv = ROOT / ".private"
    if not (priv / "decision_history.json").exists():
        pytest.skip(".private/ is not on this machine")
    out = json.loads(LEDGER.read_text())
    for p in (priv / "decision_history.json", priv / "supervisor_texts.json", ROOT / "docs" / "comparison_runs.json"):
        out.update(json.loads(p.read_text()))
    return out


@pytest.fixture(scope="module")
def manifest():
    with open(MANIFEST) as fh:
        return json.load(fh)["characteristics"]


MOMENTUM_ROWS = {7, 12, 13, 14}


def test_momentum_rows_skip_exactly_one_month(manifest):
    """KPP's '6-2 momentum' (Appendix A, p.2002): for the return of month t+1 the
    five returns t-5..t-1 are used and month t is skipped. The column dated t is
    built over t-5..t-1 (window ends at t-1) and the pipeline shifts it one
    month (pipeline_lag 1). Lag 0 with that window is 6-1 (error 79); lag 1 with
    a window ending at t-2 would be 7-3 (error 30)."""
    for name, r in manifest.items():
        if r["row"] in MOMENTUM_ROWS:
            assert r["pipeline_lag"] == 1, f"{name}: pipeline_lag {r['pipeline_lag']}, expected 1"
            assert "t-5 to t-1" in str(r.get("window", "")), f"{name}: window text does not end at t-1"
    assert manifest["Mom. 6m log(Spread)"]["pipeline_lag"] == 1


def test_every_characteristic_row_is_shifted_once(manifest):
    """Signal lag: every row carries pipeline_lag 1 (the constant is synthetic)."""
    for name, r in manifest.items():
        if r.get("panel_column") is None:
            continue
        assert r["pipeline_lag"] == 1, f"{name}: pipeline_lag {r['pipeline_lag']}"


def test_comparison_runs_in_the_supervisor_document_match_the_register(ledger):
    """Every row of the comparison-run table of the strategy document maps to register entries
    that are not retired or superseded, and every register entry is either
    mapped or listed as a deliberate omission with a reason."""
    reg = {x["id"]: x for x in ledger["sensitivity_register"]}
    sd = ledger["supervisor_documents"]
    amap = sd["comparison_run_register_map"]
    omitted = sd["omitted_from_supervisor_documents"]
    sec = [s for s in sd["strategy_document"]["sections"] if "Comparison runs" in s["heading"]][0]
    table = [it for it in sec["items"] if it["type"] == "table"][0]
    labels = [row[0] for row in table["rows"]]
    assert set(labels) == set(amap), f"comparison-run rows and the register map differ: {set(labels) ^ set(amap)}"
    for label, ids in amap.items():
        for sid in ids:
            assert sid in reg, f"{label}: {sid} is not a register entry"
            st = reg[sid]["status"].upper()
            assert not st.startswith(("RETIRED", "SUPERSEDED")), f"{label}: {sid} is retired or superseded"
    covered = {sid for ids in amap.values() for sid in ids} | set(omitted)
    missing = sorted(set(reg) - covered)
    assert not missing, f"register entries neither in the comparison-run table nor listed as omitted: {missing}"
    stray = sorted(set(omitted) & {sid for ids in amap.values() for sid in ids})
    assert not stray, f"listed both as omitted and as mapped: {stray}"


def test_pending_builds_list_matches_decision_statuses(ledger):
    """A decision whose status says it is not built, or built differently, must be
    in _build_status.pending_builds, so the documents can say so."""
    pending = "\n".join(ledger["_build_status"]["pending_builds"])
    for key, d in ledger["decisions"].items():
        text = json.dumps(d)
        if re.search(r"NOT BUILT|BUILT DIFFERENTLY|to be rebuilt|build differs", text):
            assert key in pending, f"decision {key} is unbuilt but not in pending_builds"


def test_country_wording(ledger):
    """OSBAP's country column is FISD's issuer country of domicile (stage0
    DATA_DICTIONARY.md line 120), not the country of issuance."""
    txt = json.dumps(ledger["data_specification"])
    assert "country of issuance;" not in txt


def test_no_arm_word_in_register(ledger):
    """House rule: 'comparison run' or 'sensitivity run', never 'arm'."""
    hits = []
    for x in ledger["sensitivity_register"]:
        if re.search(r"\barm\b", x["status"]):
            hits.append(x["id"])
    # entries written before the rule are tolerated only if listed here
    tolerated = {"S15", "S17"}
    assert set(hits) <= tolerated, f"'arm' used in register entries {sorted(set(hits) - tolerated)}"


def test_the_manifest_feeds_all_29_characteristics_to_the_model():
    """A note appended to a row's build_status must not make the generator write panel_column null (the model would
    then run on 28 characteristics). Every row 1 to 29 must declare a column; only the constant (row 30) declares none."""
    import json
    from pathlib import Path
    m = json.loads((Path(__file__).resolve().parents[1] / "reference_pipeline/characteristic_manifest.json")
                   .read_text())["characteristics"]
    missing = sorted((v["row"], k) for k, v in m.items() if v["row"] != 30 and not v.get("panel_column"))
    assert not missing, f"rows with no model column: {missing}"
    assert sum(1 for v in m.values() if v.get("panel_column")) == 29
