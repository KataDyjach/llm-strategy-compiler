"""
Root conftest for pytest.

Its presence at the repository root is the point: under pytest's default
"prepend" import mode, the directory containing the topmost conftest.py is
inserted at the front of sys.path, which makes `llm_pipeline` importable from
the test modules without installing the project.

Without this file, `pytest tests/` fails with ModuleNotFoundError while
`python -m pytest tests/` succeeds, because the latter adds the working
directory to sys.path and the console script does not. That asymmetry is a
recurring source of spurious failures, so it is removed here rather than
worked around at each invocation.

A note on mutation testing and lazily-imported compiled extensions follows
the docstring.
"""

# NOTE on mutation testing and compiled extensions.
#
# Pre-importing numpy here does not stop mutmut hitting CPython's refusal to
# load a compiled extension twice in one process: mutmut reaches the second
# load regardless of what sys.modules holds at session start. A guarded import
# that silently suppressed ImportError would hide exactly that error, so none
# is made.
#
# The one affected test is deselected for the mutmut run only, in
# pyproject.toml, where the reasoning is written out in full. It still runs in
# ./check.sh.
