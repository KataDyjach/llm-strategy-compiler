"""Task-scoped A/B pilot views. Each view is rendered from the same draft rule list."""
import hashlib
import json
from pathlib import Path

RULES = Path(__file__).resolve().parents[2] / "reference_pipeline" / "pilot_rules_2026_11_05.json"
SOURCES = ("pilot_a", "pilot_b")
ROWS = (13, 20, 21)
OUTPUT = ("Write the result to /output/result.parquet with exactly three columns: cusip (string, the 9-character bond CUSIP as in the "
          "inputs), date (the month end of the bond-month, datetime64), value (float64; NaN where the characteristic is not defined). "
          "One row per bond-month of panel keys you can compute; bond-months you leave out count as missing. Write on each bond-month "
          "the value dated at that month itself: the one-month lag between a characteristic and the return it predicts is applied by a "
          "later step of the study, not by this module, so do not shift the values. Read inputs only from /inputs; there is no network. "
          "Use only numpy, pandas, pyarrow and scipy.")


def view(source):
    if source not in SOURCES:
        raise ValueError("Unknown pilot condition")
    records = json.loads(RULES.read_text())
    result = {}
    for task, groups in records.items():
        result[task] = list(groups["common"])
        if source == "pilot_b":
            result[task].extend(groups["resolved"])
    return result


def fingerprint(source):
    return hashlib.sha256(json.dumps(view(source), sort_keys=True).encode()).hexdigest()


def shared_schema(schema):
    """Retain field metadata, with a shared description for the supplied momentum."""
    result = {}
    for name, entry in schema.items():
        result[name] = dict(entry)
        if name == "panel.parquet":
            result[name]["column_notes"] = dict(entry["column_notes"], ff17num="Supplied dated FF17 industry code (1 to 17).", ff30num="Supplied dated FF30 industry code (1 to 30).")
        if name == "oracle_mom6.parquet":
            result[name]["column_notes"] = dict(entry["column_notes"], mom6_m="Supplied six-month bond momentum in decimal return units.")
    return result
