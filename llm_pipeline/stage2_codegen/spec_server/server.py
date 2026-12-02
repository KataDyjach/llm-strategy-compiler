"""C1, the stage-two MCP server.

One server, one oracle and one specification source per process, both fixed when it starts:
  STAGE2_ORACLE  oracle_1 (default; KPP's words) or oracle_2 (Kelly and Pruitt (2022)'s posted file and code). With oracle_2 the
                 resolution layer's Oracle 2 view is served: each row's oracle_2 sub-block where it has one, Oracle 1's spec where
                 the two agree; the data contract is Oracle 2's.
  STAGE2_SOURCE  ledger (the source name of the resolution layer's served copy), extraction (stage one's adjudicated consensus, v36; Oracle 1 only)
                 or name_only (the characteristic's name and the data contract, no definition).
Every tool takes the oracle's name as an argument and refuses the other one, so no call can confuse the two. No tool returns a data row (no WRDS or OSBAP row enters a prompt). The
server refuses to start if the served copy's sha256 differs from the one recorded in data/_build/served_ledger_report_2026-10-20.json.

Run (the generator starts it itself):  STAGE2_ORACLE=oracle_1 STAGE2_SOURCE=ledger python3 llm_pipeline/stage2_codegen/spec_server/server.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen.contract import OUTPUT, contract_for, generated_rows, strip_construction_rules  # noqa: E402

from llm_pipeline.stage2_codegen import pilot_spec

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:                                    # newer SDKs renamed the class
    from mcp.server.mcpserver import MCPServer as FastMCP  # type: ignore

SOURCE = os.environ.get("STAGE2_SOURCE", "ledger")
ORACLE = os.environ.get("STAGE2_ORACLE", "oracle_1")
if SOURCE not in ("ledger", "ledger_norules", "extraction", "name_only", *pilot_spec.SOURCES):
    raise SystemExit(f"STAGE2_SOURCE must be ledger, ledger_norules, extraction or name_only, got {SOURCE!r}")
if ORACLE != "oracle_1":
    raise SystemExit(f"STAGE2_ORACLE must be oracle_1 (Oracle 2 is dropped from the study), got {ORACLE!r}")
if SOURCE == "extraction" and ORACLE != "oracle_1":
    raise SystemExit("the extraction source describes KPP's paper only; it has no Oracle 2 view")
SERVED = ROOT / "reference_pipeline" / "strategy_served.json"
REPORT = ROOT / "data" / "_build" / "served_ledger_report_2026-10-20.json"
EXTRACTION = ROOT / "results" / "stage1" / "consensus_spec_v36_adjudicated.json"
SCHEMA = ROOT / "data" / "stage2_l1" / "schema.json"

served_text = SERVED.read_text(encoding="utf-8")
SHA = hashlib.sha256(served_text.encode()).hexdigest()
if json.loads(REPORT.read_text())["served_sha256"] != SHA:
    raise SystemExit("strategy_served.json differs from the recorded hash: run python3 tools/build_from_ledger.py")
LEDGER = json.loads(served_text)
CHARS = LEDGER["characteristics"]
STRATEGY = LEDGER["strategy"]
CONTRACT = contract_for(ORACLE)
EXTR = json.loads(EXTRACTION.read_text(encoding="utf-8")) if SOURCE == "extraction" else {}
EXTR_CHARS = {c["name"]: c for c in EXTR.get("characteristic_specification", {}).get("characteristics", [])}
SCHEMA_DATA = json.loads(SCHEMA.read_text()) if SCHEMA.exists() else {}
LEVEL_SCHEMA = ROOT / "data" / "stage2_levels" / ORACLE / "schema.json"          # levels L2 to L4
LEVEL_SCHEMA_DATA = json.loads(LEVEL_SCHEMA.read_text()) if LEVEL_SCHEMA.exists() else {}
PILOT = pilot_spec.view(SOURCE) if SOURCE in pilot_spec.SOURCES else None
if PILOT is not None:
    SCHEMA_DATA = pilot_spec.shared_schema(SCHEMA_DATA)
NAMES = {name: row for row, (name, *_rest) in CONTRACT.items()}
STRATEGY_SECTIONS = {"data_specification": "data_specification", "return_construction": "return_construction_specification",
                     "characteristic_standardisation": "characteristic_specification", "estimation": "estimation_specification",
                     "portfolio_construction": "portfolio_construction_specification", "evaluation": "evaluation_specification"}

mcp = FastMCP("kpp-spec-server")
TASK = os.environ.get("STAGE2_TASK", "levels")     # run_l1.py sets L1; the level contracts are then refused


def _errors_as_results(fn):
    """A wrong call returns its reason as the tool's result (without it the MCP client shows only 'Error executing
    tool ...')."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except ValueError as e:
            return {"error": str(e)}
    return wrapper


def _oracle(oracle: str) -> None:
    if oracle != ORACLE:
        raise ValueError(f"this server serves {ORACLE} only; call the tool with oracle={ORACLE!r}")


SERVED_BY_NAME = {"Spread": 18, "Duration": 6}   # served as inputs, entries readable by name as documented


def _check(name: str, entry: bool = False) -> int:
    """Row of a characteristic. entry=True (get_characteristic) also accepts the two rows served as inputs, Spread and Duration,
    whose entries other rows refer to ("oas as in row 18"); they have no data contract of their own."""
    if name in NAMES:
        return NAMES[name]
    if entry and name in SERVED_BY_NAME and name in CHARS:
        return SERVED_BY_NAME[name]
    if name in SERVED_BY_NAME:
        raise ValueError(f"{name!r} is served as an input and has no data contract of its own")
    raise ValueError(f"unknown characteristic {name!r}; call list_characteristics")


@mcp.tool()
@_errors_as_results
def server_info() -> dict:
    """Which oracle this server serves. Pass the oracle named here to every other tool."""
    return {"oracle": ORACLE}       # the source and the file fingerprint are not shown to the model


def list_characteristics(oracle: str) -> list[dict] | dict:   # dict: {"error": reason}
    _oracle(oracle)
    rows = pilot_spec.ROWS if (PILOT is not None and TASK == "L1") else generated_rows(ORACLE)
    return [{"row": row, "name": CONTRACT[row][0]} for row in rows]


# the tool descriptions say what the pilot routes return
list_characteristics.__doc__ = (
    "The characteristics of this task, with their row number in the paper's table."
    if PILOT is not None else
    "The characteristics to implement, with their row number in the paper's table. Rows served as inputs (Spread, Duration and "
    "Face value; under Oracle 1 also Bond age) are not listed; their entries can still be read by name with get_characteristic.")
list_characteristics = mcp.tool()(_errors_as_results(list_characteristics))


def get_characteristic(name: str, oracle: str) -> dict:
    _oracle(oracle)
    row = _check(name, entry=True)
    if PILOT is not None:
        if row not in pilot_spec.ROWS or TASK != "L1":     # a level task of the pilot reads only its own sections
            raise ValueError("This entry is outside the task.")
        return {"row": row, "name": name, "specification": PILOT[name]}
    if SOURCE == "ledger":
        return {"row": row, "name": name, **CHARS[name]}
    if SOURCE == "ledger_norules":       # the comparison family without the served construction rules
        return {"row": row, "name": name, **strip_construction_rules(CHARS[name])}
    if SOURCE == "extraction":
        c = EXTR_CHARS.get(name)
        return {"row": row, "name": name, **(c or {"note": "the extraction has no entry for this characteristic"})}
    return {"row": row, "name": name}


get_characteristic.__doc__ = (
    "The specification of one characteristic of this task: the sentences that define it."
    if PILOT is not None else
    "The specification of one characteristic: its definition, formula, window, frequency and lag, source data and the recorded "
    "decisions.")
get_characteristic = mcp.tool()(_errors_as_results(get_characteristic))


@mcp.tool()
@_errors_as_results
def get_strategy_section(section: str, oracle: str) -> dict:
    """One section of the strategy specification: data_specification, return_construction, characteristic_standardisation,
    estimation, portfolio_construction or evaluation (timing conventions, sample, filters)."""
    _oracle(oracle)
    if PILOT is not None:
        if section not in STRATEGY_SECTIONS or section not in PILOT or TASK != "L2":
            raise ValueError("This section is outside the task.")
        return {"specification": PILOT[section]}
    if section not in STRATEGY_SECTIONS:
        raise ValueError(f"section must be one of {sorted(STRATEGY_SECTIONS)}")
    if SOURCE in ("ledger", "ledger_norules"):
        return STRATEGY[section]
    if SOURCE == "extraction":
        return EXTR.get(STRATEGY_SECTIONS[section]) or {}
    return {"note": "this source serves no strategy specification"}


@mcp.tool()
@_errors_as_results
def get_data_contract(name: str, oracle: str) -> dict:
    """The data contract for the characteristic you implement (in a level task: for the level, 'L2', 'L3' or 'L4'): the input
    files the code may read under /inputs (columns, types, row counts; no data values), and the required output."""
    _oracle(oracle)
    if PILOT is not None:
        allowed = {CONTRACT[row][0] for row in pilot_spec.ROWS} if TASK == "L1" else {"L2"}
        if name not in allowed:
            raise ValueError("This contract is outside the task.")
    if name in ("L2", "L3", "L4") and TASK == "L1":
        raise ValueError("level contracts are not available in this task; ask for the characteristic's own data contract")
    if name in ("L2", "L3", "L4") and TASK in ("L2", "L3", "L4") and name != TASK:     # only the task's own level
        raise ValueError(f"this task is level {TASK}; the contract of {name} is not available in it")
    if name in ("L2", "L3", "L4"):
        from llm_pipeline.stage2_codegen.levels import CONTRACT as LEVEL_CONTRACT   # imported under its own name, so it never shadows a global
        c = LEVEL_CONTRACT[name]
        output = c["output"]
        if PILOT is not None:
            output = ("Write /output/prepared_panel.parquet with cusip, month-end date, the 29 standardised characteristics under their input column names (the columns of chars.parquet other than cusip and date, oas and spread_dur among them, every one ranked), r_exc, r_dts and scale_den. The input characteristic dates are their construction months. Join on bond and calendar month. Write one row for each eligible bond-month.")
        return {"level": name, "task": c["title"], "specification_sections": c["sections"] if SOURCE in ("ledger", "ledger_norules", *pilot_spec.SOURCES) else [],
                "inputs": {f: LEVEL_SCHEMA_DATA.get(name, {}).get(f, "schema not built yet") for f in c["inputs"][ORACLE]},
                "output": output}
    row = _check(name)
    files = CONTRACT[row][3]
    return {"row": row, "name": name, "inputs": {f: SCHEMA_DATA.get(f, "schema not built yet") for f in files},
            "output": pilot_spec.OUTPUT if PILOT is not None else OUTPUT}


if __name__ == "__main__":
    mcp.run()
