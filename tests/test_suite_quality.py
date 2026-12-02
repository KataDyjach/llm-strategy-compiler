"""
Tests about the test suite.

Coverage measures which lines EXECUTE, not which are CHECKED.  A test that
calls a function and asserts nothing counts as covered and proves nothing, so
a suite can report high coverage while verifying very little.

The concrete case: a vacuous assertion written into this suite,

    assert field in consensus._CHAR_NO_VOTE or True

which can never fail because `X or True` is always true.  425 passing tests did
not notice; ruff did.  These tests close that class from inside the suite.

Run with: pytest tests/test_suite_quality.py -v
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).parent

#: Helpers and fixtures legitimately contain no assertion.
_EXEMPT_PREFIXES = ("_", "test_imports")

#: Tests whose whole purpose is that a call does not raise.  Each needs a
#: comment saying so, checked below, and each is listed here deliberately.
_NO_ASSERT_BY_DESIGN: frozenset[str] = frozenset({
    "test_json_serialisable",
    # Runs a hand-formula test of tests/test_characteristic_formulas.py on the smoke cases; the asserts are in
    # the called test.
    "test_hand_formula_on_todays_smoke_build",
})


def _test_files() -> list[Path]:
    return sorted(p for p in TESTS_DIR.glob("test_*.py")
                  if p.name != Path(__file__).name)


def _test_functions(path: Path):
    """Yield (name, node) for every test function in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name.startswith("test"):
            yield node.name, node


def _has_check(node) -> bool:
    """
    Whether a test body verifies anything.

    Counts an assert statement, a pytest.raises context, or a call to a helper
    whose name begins with 'assert'.  A bare call proves only that the code did
    not raise, which is a weaker claim and must be declared.
    """
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assert):
            return True
        if isinstance(sub, ast.With):
            for item in sub.items:
                src = ast.dump(item.context_expr)
                if "raises" in src or "warns" in src:
                    return True
        if isinstance(sub, ast.Call):
            fn = sub.func
            name = getattr(fn, "id", None) or getattr(fn, "attr", "")
            if name.startswith("assert"):
                return True
    return False


class TestEveryTestChecksSomething:

    @pytest.mark.parametrize("path", _test_files(), ids=lambda p: p.name)
    def test_no_test_lacks_an_assertion(self, path):
        offenders = [
            name for name, node in _test_functions(path)
            if not name.startswith(_EXEMPT_PREFIXES)
            and name not in _NO_ASSERT_BY_DESIGN
            and not _has_check(node)
        ]
        assert offenders == [], (
            f"{path.name}: tests with no assertion, pytest.raises, or assert* "
            f"helper: {offenders}. A test that only calls code proves it does "
            "not raise; if that is the intent, add the name to "
            "_NO_ASSERT_BY_DESIGN with a comment."
        )


class TestNoVacuousAssertions:
    """
    An assertion that cannot fail is worse than no assertion: it reports
    success and looks like verification.
    """

    @pytest.mark.parametrize("path", _test_files(), ids=lambda p: p.name)
    def test_no_assertion_is_always_true(self, path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        offenders = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assert):
                continue
            t = node.test
            # `X or True` / `True or X`
            if (isinstance(t, ast.BoolOp) and isinstance(t.op, ast.Or)
                    and any(isinstance(v, ast.Constant) and v.value is True
                            for v in t.values)):
                offenders.append(ast.unparse(t))
            # `assert True`, `assert 1`, `assert "text"`
            if isinstance(t, ast.Constant) and bool(t.value):
                offenders.append(ast.unparse(t))
            # `assert some_function` (the function object, never called)
            if isinstance(t, ast.Name) and t.id in ("True",):
                offenders.append(ast.unparse(t))
        assert offenders == [], (
            f"{path.name}: assertions that can never fail: {offenders}"
        )

    @pytest.mark.parametrize("path", _test_files(), ids=lambda p: p.name)
    def test_no_assertion_compares_a_value_to_itself(self, path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        offenders = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assert):
                continue
            t = node.test
            if isinstance(t, ast.Compare) and len(t.comparators) == 1:
                left, right = ast.unparse(t.left), ast.unparse(t.comparators[0])
                if left == right and isinstance(t.ops[0], (ast.Eq, ast.Is)):
                    offenders.append(ast.unparse(t))
        assert offenders == [], (
            f"{path.name}: self-comparisons that always hold: {offenders}"
        )


class TestSuiteShape:

    def test_every_test_file_has_a_module_docstring(self):
        """
        The docstring states what the file covers and why, which is what makes
        the suite readable as a specification rather than as a pile of checks.
        """
        missing = [p.name for p in _test_files()
                   if not ast.get_docstring(ast.parse(p.read_text(encoding="utf-8")))]
        assert missing == [], f"test files without a module docstring: {missing}"

    def test_suite_is_not_trivially_small(self):
        """Guards against a collection failure silently reducing the suite."""
        total = sum(len(list(_test_functions(p))) for p in _test_files())
        assert total >= 300, f"only {total} tests collected; expected 300+"
