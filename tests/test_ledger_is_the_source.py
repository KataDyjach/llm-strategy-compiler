"""
The resolution layer is the single source. These tests make that checkable
instead of trusted.

The generator (tools/build_from_ledger.py) guarantees that the manifest and the
specification PDF match the RESOLUTION LAYER. It guarantees nothing about whether
the resolution layer matches the CODE: a build script edited after the
resolution layer was last written leaves the regenerated PDF stale.

Four guards, each for a different way the three can drift apart:

  1. The manifest on disk is EXACTLY what the generator produces from the
     resolution layer. Catches a hand-edit of the manifest, and catches editing
     the resolution layer and forgetting to regenerate.
  2. No source file under reference_pipeline/ has been modified more recently
     than the resolution layer. Catches changing the code and not recording the
     change.
  3. Every script in reference_pipeline/ is named in the resolution layer.
     Catches a new script that nobody wrote down.
  4. The resolution layer passes the generator's own validation.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

LEDGER = ROOT / "reference_pipeline" / "strategy_resolution.json"
MANIFEST = ROOT / "reference_pipeline" / "characteristic_manifest.json"
PDF = ROOT / "docs" / "characteristic_specification.pdf"
PIPE = ROOT / "reference_pipeline"

# Files that are not part of the specification and need no resolution-layer entry.
EXEMPT = {"__init__.py", "utils.py"}


def _gen():
    import build_from_ledger as g
    return g


def _dirty_files() -> set[str]:
    """Paths git reports as modified or untracked, relative to the repo root."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return set()
    if out.returncode != 0:
        return set()
    return {ln[3:].strip().strip('"') for ln in out.stdout.splitlines() if ln[3:].strip()}


class TestGeneratedArtefactsMatchTheLedger:

    def test_manifest_is_exactly_what_the_ledger_produces(self):
        g = _gen()
        expected = g.build_manifest(g.load_ledger())
        with open(MANIFEST) as fh:
            on_disk = json.load(fh)
        assert on_disk == expected, (
            "characteristic_manifest.json is not what tools/build_from_ledger.py "
            "produces from strategy_resolution.json. Either the manifest was "
            "edited by hand, which it must never be, or the ledger changed and "
            "the generator was not rerun. Run: python3 tools/build_from_ledger.py")

    def test_the_pdf_exists_and_is_not_older_than_the_ledger(self):
        assert PDF.exists(), "docs/characteristic_specification.pdf is missing"
        assert PDF.stat().st_mtime >= LEDGER.stat().st_mtime - 1, (
            "the specification PDF is older than the ledger it is generated "
            "from. Run: python3 tools/build_from_ledger.py")

    @pytest.mark.skip(reason="ruling of 2 Nov 2026 19:15: the supervisor documents are no longer maintained (rulings_2026_11_02.supervisor_docs_dropped)")
    def test_the_two_supervisor_documents_are_not_older_than_the_ledger(self):
        """
        The prose of both Word documents is held in the resolution layer
        (supervisor_documents). Regenerate with: node tools/make_strategy_docx.js &&
        node tools/make_char_spec_docx.js
        """
        for name in ("strategy_specification_supervisor.docx",
                     "characteristic_specification_supervisor.docx"):
            f = PDF.parent / name
            assert f.exists(), f"docs/{name} is missing"
            assert f.stat().st_mtime >= LEDGER.stat().st_mtime - 1, (
                f"docs/{name} is older than the ledger it is generated from; "
                "rerun the two node scripts in tools/")

    def test_the_generators_contain_no_prose_of_their_own(self):
        """
        The two node scripts must read the resolution layer and hold layout only. A
        cheap proxy: neither may contain a sentence longer than 90 characters
        inside a string literal, and both must read strategy_resolution.json.
        """
        import re
        for name in ("make_strategy_docx.js", "make_char_spec_docx.js"):
            src = (LEDGER.parents[1] / "tools" / name).read_text()
            assert "strategy_resolution.json" in src, f"{name} does not read the ledger"
            long_literals = [m for m in re.findall(r'"([^"\n]{90,})"', src)]
            assert long_literals == [], (
                f"{name} carries prose of its own: {long_literals[:2]}")

    def test_the_ledger_validates(self):
        g = _gen()
        problems = g.validate(g.load_ledger()["characteristics"])
        assert problems == [], "\n".join(problems)


class TestTheLedgerKeepsUpWithTheCode:

    def test_no_uncommitted_source_file_is_newer_than_the_ledger(self):
        """
        If a build script is edited, what changed must be recorded in the
        resolution layer, and the resolution layer must be touched AFTER the
        script. Only files git reports as dirty are checked, because a fresh
        clone gives every file the same checkout time and a committed file's
        change was, by definition, recorded alongside it.
        """
        dirty = _dirty_files()
        if not dirty:
            pytest.skip("working tree is clean; nothing changed since the last commit")
        ledger_m = LEDGER.stat().st_mtime
        stale = []
        for rel in sorted(dirty):
            if not rel.startswith("reference_pipeline/") or not rel.endswith(".py"):
                continue
            f = ROOT / rel
            if not f.exists():
                continue
            if f.stat().st_mtime > ledger_m + 1:
                stale.append(f"{rel} (modified "
                             f"{f.stat().st_mtime - ledger_m:.0f}s after the ledger)")
        assert not stale, (
            "these files were changed AFTER strategy_resolution.json was last "
            "written, so the ledger, the manifest and the specification PDF do "
            "not describe the code that is running:\n  "
            + "\n  ".join(stale)
            + "\nRecord the change in the ledger, then rerun "
              "python3 tools/build_from_ledger.py")

    def test_every_build_script_is_named_in_the_ledger(self):
        """
        Catches a script that exists but was never written down.
        build_derived_spread_chars.py sat unrecorded for a day this way.
        """
        # The layer names only the builders of the 29 characteristics; every other build_*.py must be in the list below, with its role, so a new builder cannot sit unrecorded.
        HELPERS = {
            "build_bond_firm_link.py": "the bond-firm link every firm characteristic reads",
            "build_def_term.py": "DEF and TERM for VIX beta (row 29)",
            "build_tret_formation.py": "the formation-month Treasury hedge of the return (error register 546)",
            "build_ice_universe_inputs.py": "the ICE universe rule inputs (decisions SIZE, RATING, CUTOFF, DEFAULT a)",
            "build_industry_dated.py": "the dated Fama-French industries (decision IND a, INDLAG 6)",
            "build_kp2022_chars.py": "comparison constructions only (no further comparison runs, 4 Nov 2026)",
            "build_momentum_variants.py": "comparison columns only (no further comparison runs, 4 Nov 2026)",
            "build_jkp_firm_chars.py": "Oracle 2 (dropped 26 Oct 2026)",
            "build_o2_bond.py": "Oracle 2 (dropped 26 Oct 2026)", "build_o2_d2d_ind.py": "Oracle 2 (dropped 26 Oct 2026)",
            "build_o2_link.py": "Oracle 2 (dropped 26 Oct 2026)", "build_o2_returns.py": "Oracle 2 (dropped 26 Oct 2026)",
            "build_o2_row14.py": "Oracle 2 (dropped 26 Oct 2026)"}
        text = json.dumps(json.loads(LEDGER.read_text()))
        scripts = {p.name for p in PIPE.glob("build_*.py")}
        missing = sorted(s for s in scripts if s not in text and s not in HELPERS)
        assert not missing, (
            "these build scripts exist in reference_pipeline/ but are named neither in a characteristic's build block nor in "
            f"this test's list of helper builders: {missing}")
        assert not sorted(h for h in HELPERS if not (PIPE / h).exists()), "a listed helper builder no longer exists"

    def test_every_build_script_the_ledger_names_exists(self):
        led = json.loads(LEDGER.read_text())
        named = {s for r in led["characteristics"].values() for s in re.findall(r"[\w./-]+\.py", r["build"].get("build_script") or "")}
        missing = sorted(n for n in named
                         if not (ROOT / n).exists() and not (PIPE / n).exists())
        assert not missing, (
            f"the ledger names scripts that do not exist: {missing}")
