"""Neutral-wording guard over the whole repository: no project file names a person or refers to one in the third
person. Scanned: every .py, .sh, .js, .json, .md, .txt, .toml, .ini, .yml file under the project root except
data/_build/, archive/, _to_delete/, work/, results/, logs/, output/, papers/, mutants/, notebooks/, evaluation/, the vendored
repositories under data/ (MCP_layer, trace-data-pipeline), PyBondLab/, ipca_pruitt/, __pycache__, .git, and docs/private_decision_log.md
(the one file that keeps the wording of instructions; not submitted). The served file is covered twice: here and by
tests/test_audit_v2_2026_10_24.py (which also forbids our own dates in what the model reads).
The name is matched in any case and inside identifiers (a variable in capitals); the pattern spells it with an escape so this
file does not hold it, and no cleanup tool is exempt."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r"(?i)(?<![a-z])\x6bata(?![a-z])")
THIRD = re.compile(r"\bthe author's\b|\bthe student\b")
SKIP_DIRS = {"data/_build", "archive", "_to_delete", "work", "results", "logs", "output", "papers", "mutants", "notebooks", "evaluation",
             "data/MCP_layer", "data/trace-data-pipeline repo", "PyBondLab", "ipca_pruitt", ".git", "data/_scratch", ".private", "_recovery_2026-11-24"}
SKIP_FILES = {"docs/private_decision_log.md"}
EXT = {".py", ".sh", ".js", ".json", ".md", ".txt", ".toml", ".ini", ".yml"}


def files():
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in EXT:
            continue
        rel = str(p.relative_to(ROOT))
        if "__pycache__" in rel or rel in SKIP_FILES or any(rel == d or rel.startswith(d + "/") for d in SKIP_DIRS):
            continue
        yield rel, p


def test_no_name_anywhere_in_the_project_files():
    hits = []
    for rel, p in files():
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").split("\n")):
            if NAME.search(line):
                hits.append(f"{rel}:{i + 1}")
    assert not hits, f"{len(hits)} lines name the author: {hits[:15]}"


def test_no_third_person_reference_in_submitted_files():
    """Submitted files: the resolution layer, the served file, the code, the tests, the tools. The private logs
    (RESEARCH_LOG.md, docs/, QUEUE.md) may use third-person wording."""
    hits = []
    for rel, p in files():
        if not (rel.startswith(("reference_pipeline/", "llm_pipeline/", "tests/", "tools/")) or rel in ("check.sh", "README.md")):
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").split("\n")):
            if THIRD.search(line):
                hits.append(f"{rel}:{i + 1}")
    assert not hits, f"{len(hits)} lines refer to the author in the third person: {hits[:15]}"
