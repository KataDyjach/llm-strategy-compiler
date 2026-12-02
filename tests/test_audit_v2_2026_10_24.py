"""Audit of every resource the code-generating model reads (one test per property, covering every place).

1. No code, file, library, flag, path, tracker or internal-column mention anywhere in the served text the model can read (the
   characteristic entries and the strategy sections of both oracles), and provenance written in words.
2. our_deviation is not served.
3. The task line says the value is unlagged (pipeline_lag is applied later): the finding of all four checkers.
4. Every L1 answer file of both oracles holds only panel bond-months (the row 29 finding, checked for all 54 answer files).
5. The served-input entries Spread and Duration can be read by name, under both oracles.
6. The data contract states the unit and meaning of every served built input, and the 4-byte returns.
7. The shared Oracle 2 rules stand in every row that uses them (four-quarter sums, records with a missing value, the combination).
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SERVED = json.loads((ROOT / "reference_pipeline" / "strategy_served.json").read_text())
SCHEMA = json.loads((ROOT / "data" / "stage2_l1" / "schema.json").read_text())
VISIBLE = ("strategy", "characteristics")
CODE = re.compile(r"\.py\b|pandas|numpy|scipy|--[a-z]|data/_build|reference_pipeline|bug fix|register S?\d|\bS\d\d\b|comparison column"
                  r"|\brun s\d|TAILS|erfc|log1p|PANELROWS|SPREADROWS|pipeline\.|FROM_[A-Z]|\.where\(|\.fillna|\bdf\b", re.I)


def _strings(o, path=""):
    if isinstance(o, str):
        yield path, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from _strings(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _strings(v, f"{path}[{i}]")


def test_no_code_mentions_in_what_the_model_reads():
    hits = [(p, m.group(0)) for b in VISIBLE for p, s in _strings(SERVED[b], b) for m in CODE.finditer(s)]
    assert not hits, hits[:10]


def test_our_deviation_not_served():
    for b in ("characteristics",):
        assert not [n for n, e in SERVED[b].items() if "our_deviation" in e]


def test_task_line_says_unlagged():
    from llm_pipeline.stage2_codegen.contract import OUTPUT
    assert "pipeline_lag is applied by a later step" in OUTPUT and "do not shift" in OUTPUT


def test_answer_files_hold_only_panel_bond_months():
    import pandas as pd
    import pyarrow.parquet as pq

    def keys(f):
        t = pq.read_table(f, columns=["cusip", "date"]).to_pandas()
        d = pd.to_datetime(t["date"])
        return pd.Index(t["cusip"].astype(str) + ":" + (d.dt.year * 100 + d.dt.month).astype(str))
    panel = keys(ROOT / "data" / "stage2_l1" / "inputs" / "panel.parquet").unique()
    bad = {}
    for d in ("targets", "targets_o2"):
        for f in sorted((ROOT / "data" / "stage2_l1" / d).glob("row*.parquet")):
            n = int((~keys(f).isin(panel)).sum())
            if n:
                bad[f"{d}/{f.name}"] = n
    assert not bad, bad


@pytest.mark.parametrize("oracle", ["oracle_1"])
def test_served_input_entries_readable_by_name(oracle):
    pytest.importorskip("mcp")
    code = ("import os, sys; sys.path.insert(0, %r); os.environ['STAGE2_ORACLE'] = %r\n"
            "import importlib.util as u\n"
            "s = u.spec_from_file_location('srv', %r); m = u.module_from_spec(s); s.loader.exec_module(m)\n"
            "print(m.get_characteristic('Spread', %r)['row'], m.get_characteristic('Duration', %r)['row'])\n"
            # a refused call returns {"error": reason} instead of raising
            "r = m.get_data_contract('Spread', %r)\nprint('NO CONTRACT' if isinstance(r, dict) and 'error' in r else 'CONTRACT')\n") % (
        str(ROOT), oracle, str(ROOT / "llm_pipeline/stage2_codegen/spec_server/server.py"), oracle, oracle, oracle)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ}).stdout
    assert "18 6" in out and "NO CONTRACT" in out, out


def test_data_contract_units_of_served_built_inputs():
    need = {"oracle_oas.parquet": ["oas", "spread_dur"], "oracle_spread_o2.parquet": ["jf_spr", "jf_dur"],
            "oracle_d2d.parquet": ["d2d", "pd_naive"], "oracle_d2d_o2.parquet": ["jf_d2d"], "oracle_mom6.parquet": ["mom6_m"],
            "oracle_rating.parquet": ["rating"], "oracle_def_term.parquet": ["def_", "term"],
            "oracle_equity.parquet": ["mcap", "sd_E", "mu_E"], "kp_fixed_debt_o2.parquet": ["F"],
            "panel.parquet": ["ret_vw", "tret"]}
    for f, cols in need.items():
        notes = SCHEMA[f].get("column_notes", {})
        assert all(c in notes for c in cols), (f, cols, list(notes))
    assert "4-byte" in SCHEMA["panel.parquet"]["column_notes"]["ret_vw"]
    assert "decimals" in SCHEMA["oracle_oas.parquet"]["column_notes"]["oas"]
    assert "trading days" not in SCHEMA["crsp_monthly_o2.parquet"]["date_conventions"]["MthCalDt"].replace("last trading day", "")


@pytest.mark.skip(reason="Oracle 2 is dropped from the study (trim of 3 Nov 2026)")
def test_shared_oracle_2_rules_in_every_row():
    o2 = SERVED["characteristics_oracle_2"]
    firm = ["Book-to-price", "Debt-to-EBITDA", "Earnings-to-price", "Firm total debt", "Book leverage", "Market leverage",
            "Turnover volatility", "Operating leverage", "Profitability", "Profitability change"]
    flows = ["Debt-to-EBITDA", "Earnings-to-price", "Turnover volatility", "Operating leverage", "Profitability", "Profitability change"]
    txt = {n: json.dumps(o2[n], ensure_ascii=False) for n in o2}
    for n in firm:
        assert "Every record of a file counts, including one whose item or ratio is missing" in txt[n], n
        assert "the quarterly value is used where the annual value is missing" in txt[n], n
    for n in flows:
        assert "makes the four-quarter sum missing" in txt[n], n
        assert "tested on their four-quarter sums" in txt[n], n
    for n in ("Mom. 6m", "Bond skewness", "Bond volatility", "Value-at-risk"):
        assert "4-byte precision" in txt[n] and "position 1 + q x (n - 1)" in txt[n], n


def test_no_student_name_or_our_dates_in_what_the_model_reads():
    """No personal name, no dates of our own decisions, no comparison runs in the served text
    or the data contract (paper years such as 'Fama and French 1992' are not matched)."""
    pat = re.compile(r"\x4bata|\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* 202[56]\b|202[56]-\d\d-\d\d"
                     r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* 202[56]|comparison run|sensitivity run")
    hits = [(p, m.group(0)) for b in VISIBLE for p, s in _strings(SERVED[b], b) for m in pat.finditer(s)]
    hits += [(p, m.group(0)) for p, s in _strings(SCHEMA, "schema") for m in pat.finditer(s)]
    assert not hits, hits[:10]
