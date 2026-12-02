"""A name imported inside a function is local to the whole function, so if the module
also has a global of that name, every other use of it in the function fails (UnboundLocalError). This scans every module of the
stage-two and stage-three code and the reference pipeline for a function-level import that binds a module-level name; and calls
every C1 tool for every characteristic and every level, for both oracles and every source, as the pilot does."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIRS = ["llm_pipeline/stage2_codegen", "llm_pipeline/stage3_bayes_opt", "reference_pipeline"]


def _module_globals(tree: ast.Module) -> set[str]:
    out = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        out.add(n.id)
    return out


def test_no_function_import_binds_a_module_global():
    bad = []
    for d in DIRS:
        for f in sorted((ROOT / d).rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"))
            g = _module_globals(tree)
            for fn in ast.walk(tree):
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for n in ast.walk(fn):
                    if isinstance(n, (ast.Import, ast.ImportFrom)):
                        for a in n.names:
                            name = (a.asname or a.name).split(".")[0]
                            if name in g:
                                bad.append(f"{f.relative_to(ROOT)}:{n.lineno} {fn.name} imports {name!r}, a module-level name")
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("oracle,source", [("oracle_1", "ledger"), ("oracle_1", "name_only")])   # Oracle 2 dropped from the study
def test_every_server_tool_answers_every_name(oracle, source):
    pytest.importorskip("mcp")
    code = """
import json, sys
sys.path.insert(0, ".")
import llm_pipeline.stage2_codegen.spec_server.server as s
o = s.ORACLE
names = [c["name"] for c in s.list_characteristics(o)]
for n in names:
    s.get_characteristic(n, o)
    s.get_data_contract(n, o)
for lv in ("L2", "L3", "L4"):
    s.get_data_contract(lv, o)
for sec in s.STRATEGY_SECTIONS:
    s.get_strategy_section(sec, o)
print(json.dumps({"ok": len(names)}))
"""
    env = {**os.environ, "STAGE2_ORACLE": oracle, "STAGE2_SOURCE": source}
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    # the served-input rows are not listed (Oracle 1: 25 generated rows; Oracle 2: 24)
    sys.path.insert(0, str(ROOT)); from llm_pipeline.stage2_codegen.contract import generated_rows  # noqa: E702
    assert json.loads(r.stdout.strip().splitlines()[-1])["ok"] == len(generated_rows(oracle))
