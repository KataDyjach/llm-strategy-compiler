"""Check that edits to comments and docstrings leave the code's syntax tree unchanged.

The syntax tree of each Python file is parsed with the standard library's ast module. Comments are not part of
the tree. Docstrings are removed before the comparison: the first statement of a module, class or function body
is dropped when it is a plain string constant (a body left empty gets a single `pass`, on both sides alike).
Line and column numbers are not compared. Two files whose trees are identical under this comparison execute the
same statements; only their comments, docstrings, blank lines and layout can differ.

Usage:
    python tools/check_syntax_tree_unchanged.py compare BEFORE_DIR AFTER_DIR
        Compare every .py file present in both folders; print one line per file whose bytes differ.
    python tools/check_syntax_tree_unchanged.py record DIR OUT.json
        Write the SHA-256 of each file's docstring-free syntax tree (paths relative to DIR).
    python tools/check_syntax_tree_unchanged.py check DIR FINGERPRINTS.json
        Recompute the fingerprints for DIR and compare them with a recorded file.

The exit status is 0 when every compared tree is identical and 1 otherwise.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

SKIP_PARTS = {".hypothesis", "__pycache__", ".git"}


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return tree


def normalised_dump(source: str) -> str:
    return ast.dump(_strip_docstrings(ast.parse(source)), include_attributes=False)


def fingerprint(path: Path) -> str:
    return hashlib.sha256(normalised_dump(path.read_text(encoding="utf-8")).encode("utf-8")).hexdigest()


def python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if not SKIP_PARTS & set(p.relative_to(root).parts))


def compare(before: Path, after: Path) -> int:
    failures = changed = 0
    for p in python_files(after):
        rel = p.relative_to(after)
        q = before / rel
        if not q.exists():
            print(f"NEW (not compared)  {rel}")
            continue
        if q.read_bytes() == p.read_bytes():
            continue
        changed += 1
        same = normalised_dump(q.read_text(encoding="utf-8")) == normalised_dump(p.read_text(encoding="utf-8"))
        failures += not same
        print(f"{'IDENTICAL' if same else 'DIFFERENT'}  {rel}")
    print(f"{changed} edited files compared; {failures} with a different syntax tree")
    return 1 if failures else 0


def record(root: Path, out: Path) -> int:
    data = {str(p.relative_to(root)): fingerprint(p) for p in python_files(root)}
    out.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(data)} fingerprints written to {out}")
    return 0


def check(root: Path, recorded: Path) -> int:
    data = json.loads(recorded.read_text(encoding="utf-8"))
    failures = 0
    for rel, digest in sorted(data.items()):
        p = root / rel
        if not p.exists():
            print(f"MISSING    {rel}")
            failures += 1
        elif fingerprint(p) != digest:
            print(f"DIFFERENT  {rel}")
            failures += 1
    print(f"{len(data)} files checked; {failures} differ from the recorded syntax trees")
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "compare":
        return compare(Path(argv[1]), Path(argv[2]))
    if len(argv) == 3 and argv[0] == "record":
        return record(Path(argv[1]), Path(argv[2]))
    if len(argv) == 3 and argv[0] == "check":
        return check(Path(argv[1]), Path(argv[2]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
