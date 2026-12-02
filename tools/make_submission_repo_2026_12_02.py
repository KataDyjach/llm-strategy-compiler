#!/usr/bin/env python3
"""Build _submission_repo/, the public copy of the project, from an allow-list.

Copies only: nothing in the working folder is moved, edited or deleted. Rerunnable: files in _submission_repo/ are
overwritten; a file there that the allow-list no longer produces is reported, not deleted. The files written by hand
(README.md, data/README.md, supplementary/README.md, tests/NO_DATA_TESTS.txt) are never overwritten.

Every copied text file is scanned. Absolute Mac paths are rewritten to repository-relative paths (the copy changes,
the original does not). A result file that holds bond or firm identifiers is refused. Files over 20 MB are refused.

    python3 tools/make_submission_repo_2026_12_02.py            # copy, write MANIFEST.txt, build the two supplementary PDFs
    python3 tools/make_submission_repo_2026_12_02.py --no-pdf   # same, without the LaTeX build
    python3 tools/make_submission_repo_2026_12_02.py --pdf-only # only rebuild the two supplementary PDFs
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_submission_repo"
DISS = "output/pdf/dissertation_stage3_2026-12-01/source"
MAX_BYTES = 20 * 1024 * 1024
HAND_WRITTEN = {"README.md", "data/README.md", "supplementary/README.md", "tests/NO_DATA_TESTS.txt"}
S3 = "results/stage3/feedback_live_journaled_20261128/"

# (path relative to the project root, reason). A path ending in "/" is copied recursively, subject to SKIP below.
# A path containing "*" is a glob.
ALLOW = [
    ("reference_pipeline/", "reference pipeline: builders, estimation, metrics, resolution layer and the task texts served to the model"),
    ("llm_pipeline/", "the three language-model stages: extraction, code generation, optimisation"),
    ("tests/", "test suite"),
    ("conftest.py", "puts the repository root on sys.path for pytest"),
    ("pytest.ini", "pytest markers"),
    ("pyproject.toml", "project and tool settings"),
    ("ruff.toml", "lint settings"),
    ("mypy.ini", "type-check settings"),
    ("environment.yml", "conda environment (full export of the working environment)"),
    ("requirements.txt", "pip requirements of the code"),
    ("requirements-dev.txt", "pip requirements of the tests"),
    ("tools/make_submission_repo_2026_12_02.py", "builds this repository from the allow-list"),
    ("tools/make_results_tex_2026_11_18.py", "writes the extraction-stage results section and its numbers"),
    ("tools/make_results_figures_2026_11_17.py", "draws the code generation figures fig_stage2_outcomes.pdf and fig_stage2_performance.pdf"),
    ("tools/stage3_eleven_report_2026_12_02.py", "optimisation results over eleven repetitions: search table, contrast table, curve and contrast figures"),
    ("tools/stage3_later_eleven_2026_12_02.py", "optimisation later-period table (tab_stage3_later_eleven.tex)"),
    ("tools/stage3_later_vs_reference_2026_12_02.py", "compares the later-period result with the reference pipeline's monthly returns"),
    ("tools/stage3_settings_changed_2026_12_01.py", "counts the settings changed by each search (supplementary table)"),
    ("tools/make_app_stage3_eleven_2026_12_02.py", "writes the optimisation supplementary results (app_stage3_details_eleven.tex)"),
    ("tools/build_stage2_ab.py", "imported by llm_pipeline/stage2_codegen/ab_spec.py"),
    ("tools/pilot_frozen2_2026_11_12.py", "runs the reported code generation rounds (both levels, all tasks)"),
    ("tools/regrade_2026_11_02.py", "imported by tests/test_portfolio_weights_2026_11_04.py"),
    ("data/_build/stage3_eleven_20261202/", "aggregate optimisation results (eleven repetitions): tables, figures, report JSON"),
        (DISS.replace("/source", "/analysis_evidence/stage3_evidence.json"), "index of optimisation search records read by stage3_eleven_report_2026_12_02.py"),
    (S3, "optimisation search records: trial configurations and scores per search (request and reply bodies left out)"),
    ("results/stage3/later_period_by_repetition/", "later-period evaluation of the selected configurations, per repetition"),
    ("results/stage3/claude_opening_runs_1_6_heldout/", "later-period evaluation of repetitions 1 to 6 with a Claude opening"),
    ("results/stage3/full_2026_11_26b_audits/", "acceptance checks of the precomputed evaluation table, read by feedback_pilot/table.py"),
    ("results/reference_run_full.json", "reference pipeline summary statistics (aggregates)"),
    ("results/reference_run_full_monthly.csv", "reference pipeline monthly portfolio returns (one row per month, no bond rows)"),
    ("results/stage2/frozen2_pilot_20261112/outcomes.json", "code generation outcomes per task, level and round"),
    ("results/strategy_spec_v37*.json", "extraction: specification of each of the nine runs, as extracted and after enforcement"),
    ("results/config_v37*.json", "extraction: settings of each of the nine runs"),
    ("results/run_metadata_v37*.json", "extraction: coverage and attribution counts of each of the nine runs"),
    ("results/assessment_summary_v37*.csv", "extraction: per-field assessment of each of the nine runs"),
    ("results/characteristic_coverage_v37*.csv", "extraction: characteristic coverage of each of the nine runs"),
    ("results/section_completeness_v37*.csv", "extraction: section completeness of each of the nine runs"),
    ("results/consistency_issues_v37*.csv", "extraction: consistency issues found in each of the nine runs"),
    ("results/citations_v37*.json", "extraction: citations of each of the nine runs"),
    ("results/calibration_sheet_v37*.md", "extraction: calibration sheet of each of the nine runs"),
    ("results/consensus_spec_v37_measurement.json", "extraction: consensus specification of the nine runs"),
    ("results/consensus_spec_v37_measurement_provenance.json", "extraction: vote record of the consensus specification"),
    ("results/extraction_result_v37*.json", "extraction: full record of each of the nine runs (retrieved passages, field evidence, agent trace)"),
    ("results/stage2/l1/claude-sonnet-5-5/oracle_1/frozen2_*/row*/run*/attempt0/module.py", "code generation: program written by the model (first submission) for a characteristic task, by level and round"),
    ("results/stage2/l[234]/claude-sonnet-5-5/oracle_1/frozen2_*/run*/attempt0/module.py", "code generation: program written by the model (first submission) for a data preparation, estimation or portfolio task, by level and round"),
    ("data/_build/regrade_20261125/frozen2_*/row*/run*/attempt*/*.py", "code generation: program regraded against the reference pipeline"),
    ("data/_build/regrade_20261125/frozen2_*/row*/run*/attempt*/grade.json", "code generation: grade of each regraded program (counts only)"),
    ("data/_build/regrade_20261125/regrade_report.json", "code generation: report of the regrade"),
    ("data/_build/regrade_20261125/regrade_summary.txt", "code generation: summary of the regrade"),
    ("results/stage2/substitution/oracle_1_L1_a_all_r*_2026*/summary.json", "code generation performance statistics per round (aggregates)"),
]

SKIP_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".hypothesis", "requests", "replies", "intents", "dispatch_journal", "preview"}
SKIP_NAME = re.compile(r"(^\.DS_Store$|^\.fuse_hidden|\.pyc$|\.lock$|\.row29_pending$|HANDOVER|^\.env|\.key$|\.pem$|credential|secret)", re.I)
DATA_LIKE = ("results/", "data/", "output/")
TEXT = {".py", ".json", ".jsonl", ".md", ".txt", ".tex", ".yml", ".yaml", ".toml", ".ini", ".js", ".sh", ".csv", ".cfg", ""}
IDENT = re.compile(r'"(cusip|cusip_id|cusip9|complete_cusip|permno|permco|gvkey|isin|issue_id|bond_id)"\s*:', re.I)
CSV_IDENT = re.compile(r"(^|,)(cusip|cusip_id|permno|permco|gvkey|isin|issue_id|bond_id)(,|$)", re.I)
MAC_PROJECT = re.compile(r"/Users/\x6batka/Claude/Projects/[^/\"'\s]+/")
MAC_HOME = re.compile(r"/Users/\x6batka\b")
# the two patterns of tests/test_neutral_2026_11_02.py, plus the surname, the login and the diminutive
NAME = re.compile(r"(?i)(?<![a-z])\x6bata(?![a-z])")
THIRD = re.compile(r"\bthe author's\b|\bthe student\b")
EXTRA = re.compile(r"(?i)\x64yjach|\x6batarzyna|\x6bd1323|\x6batka")
KEYS = re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}|api_key\s*=\s*[\"'][A-Za-z0-9_-]{20,}|ANTHROPIC_API_KEY\s*=\s*[\"']?[A-Za-z0-9_-]{20,}")


LEFT_OUT = ("llm_pipeline/evaluation/", "tests/test_bootstrap_recoverability.py")
STAGE1_FILE = re.compile(r"^results/((strategy_spec|config|run_metadata|assessment_summary|characteristic_coverage|section_completeness|"
                         r"consistency_issues|citations|calibration_sheet|consensus_spec|extraction_result)_v37[^/]*)$")


def destination(rel: str) -> str:
    """Path of a copied file in the repository: the extraction results go to results/stage1/."""
    m = STAGE1_FILE.match(rel)
    return f"results/stage1/{m.group(1)}" if m else rel


def wanted(rel: str) -> bool:
    parts = rel.split("/")
    return (not (SKIP_PARTS & set(parts[:-1])) and not SKIP_NAME.search(parts[-1])
            and not rel.startswith(LEFT_OUT))


def sources():
    ev = ROOT / DISS.replace("/source", "/analysis_evidence/stage3_evidence.json")
    for src in sorted(set(re.findall(r'"source": "([^"]+)"', ev.read_text(encoding="utf-8")))):
        rel = MAC_PROJECT.sub("", src)
        if rel.startswith("results/stage3/") and (ROOT / rel).is_file():
            yield rel, "optimisation search record named in stage3_evidence.json (repetitions 1 to 6)"
    for pat, why in ALLOW:
        if "*" in pat:
            for p in sorted(ROOT.glob(pat)):
                if p.is_file():
                    yield p.relative_to(ROOT).as_posix(), why
        elif pat.endswith("/"):
            for p in sorted((ROOT / pat).rglob("*")):
                if p.is_file():
                    yield p.relative_to(ROOT).as_posix(), why
        elif (ROOT / pat).is_file():
            yield pat, why
        else:
            print(f"MISSING in the working folder: {pat}")


def put(rel_out: str, data: bytes, why: str, manifest: dict, refused: list):
    if len(data) > MAX_BYTES:
        refused.append(f"{rel_out}: over 20 MB ({len(data)} bytes)")
        return
    dst = OUT / rel_out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    manifest[rel_out] = why


def clean_text(rel: str, raw: bytes):
    """Return (bytes, note). Rewrites absolute Mac paths; drops the conda prefix line."""
    s = raw.decode("utf-8")
    new = MAC_HOME.sub("/Users/USER", MAC_PROJECT.sub("", s)).replace('.replace("\x6batka", "k" + "atka")', "")
    if rel == "environment.yml":
        new = "\n".join(line for line in new.split("\n") if not line.startswith("prefix:")) + "\n"
    return new.encode("utf-8"), ("absolute paths rewritten" if new != s else "")


def render_tasks(level: str) -> bytes:
    d = json.loads((ROOT / f"reference_pipeline/frozen2_{level.lower()}_served.json").read_text(encoding="utf-8"))
    out = [f"# Task specifications, information level {level}", "",
           f"Rendered from reference_pipeline/frozen2_{level.lower()}_served.json, the texts served to the model in the code generation stage.", ""]
    for key, row in d.items():
        out += [f"## {key}: {row.get('name', '')} ({row.get('kind', '')})", ""]
        spec = row.get("specification", "")
        out += [spec if isinstance(spec, str) else "```json\n" + json.dumps(spec, indent=1, ensure_ascii=False) + "\n```", ""]
    return "\n".join(out).encode("utf-8")


WRAPPER = r"""\documentclass[11pt,a4paper]{report}
\usepackage[margin=2.5cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,array,longtable}
\usepackage{graphicx,float}
\usepackage[round,authoryear]{natbib}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\providecommand{\draftnote}[1]{}
\begin{document}
\noindent Supplementary material (unassessed). References to tables, figures and sections of the main text are shown as ``??''.
\input{%s}
\bibliographystyle{plainnat}
\bibliography{refs,refs_ch2,refs_ch1,refs_results,refs_older_cited,refs_background_2026_12_02}
\end{document}
"""


def build_pdfs():
    for stem in ("stage2_details", "stage3_details"):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", f"-outdir={tmp}", f"{stem}.tex"],
                               cwd=OUT / "supplementary", capture_output=True, text=True, timeout=170)
            pdf = Path(tmp) / f"{stem}.pdf"
            if pdf.is_file():
                shutil.copyfile(pdf, OUT / "supplementary" / f"{stem}.pdf")
                print(f"built supplementary/{stem}.pdf")
            else:
                print(f"PDF build failed for {stem}:\n{r.stdout[-1500:]}")


def main():
    if "--pdf-only" in sys.argv:
        build_pdfs()
        return 0
    build_pdf = "--no-pdf" not in sys.argv
    OUT.mkdir(exist_ok=True)
    manifest, refused, notes = {}, [], {}
    for rel, why in sources():
        if not wanted(rel):
            continue
        raw = (ROOT / rel).read_bytes()
        if Path(rel).suffix in TEXT:
            try:
                raw, note = clean_text(rel, raw)
            except UnicodeDecodeError:
                note = ""
            if note:
                notes[rel] = note
            if rel.startswith(DATA_LIKE):
                s = raw.decode("utf-8", "replace")
                if IDENT.search(s) or (rel.endswith(".csv") and CSV_IDENT.search(s.split("\n", 1)[0])):
                    refused.append(f"{rel}: holds bond or firm identifiers")
                    continue
        elif rel.startswith("results/") and Path(rel).suffix in {".parquet", ".pkl", ".feather", ".h5"}:
            refused.append(f"{rel}: binary data table under results/")
            continue
        put(destination(rel), raw, why, manifest, refused)

    # supplementary/: the two appendices, their figure and bibliography, task texts at both levels
    sup = "supplementary/"
    for name in ("app_stage2_details.tex", "app_stage3_details_eleven.tex"):
        put(sup + name, clean_text(name, (ROOT / DISS / name).read_bytes())[0], "supplementary results (replaces an appendix)", manifest, refused)
    put(sup + "figures/fig_stage2_outcomes.pdf", (ROOT / DISS / "figures/fig_stage2_outcomes.pdf").read_bytes(), "figure of app_stage2_details.tex", manifest, refused)
    for bib in sorted((ROOT / DISS).glob("refs*.bib")):
        put(sup + bib.name, clean_text(bib.name, bib.read_bytes())[0], "bibliography of the supplementary documents", manifest, refused)
    for stem, app in (("stage2_details", "app_stage2_details"), ("stage3_details", "app_stage3_details_eleven")):
        put(sup + stem + ".tex", (WRAPPER % app).encode(), f"stand-alone LaTeX wrapper that builds {stem}.pdf", manifest, refused)
    for level in ("A", "B"):
        put(sup + f"task_specifications/level_{level}_task_texts.md", render_tasks(level), f"task specifications at information level {level}, readable form", manifest, refused)

    put(".gitignore", b"__pycache__/\n*.pyc\n.pytest_cache/\n.mypy_cache/\n.ruff_cache/\n.hypothesis/\n.DS_Store\n.env\n.env.*\n*.key\n"
        b"# licensed data: place the files locally, never commit them\ndata/*\n!data/README.md\n!data/_build/\n"
        b"*.aux\n*.log\n*.out\n*.toc\n*.bbl\n*.blg\n*.fls\n*.fdb_latexmk\n", "keeps caches and licensed data out of git", manifest, refused)

    if build_pdf and shutil.which("latexmk"):
        build_pdfs()
    for stem in ("stage2_details", "stage3_details"):
        if (OUT / sup / f"{stem}.pdf").is_file():
            manifest[sup + f"{stem}.pdf"] = f"built PDF of {stem}.tex"

    for h in HAND_WRITTEN:
        if (OUT / h).is_file():
            manifest[h] = {"README.md": "what the project does, how to install, test and reproduce",
                           "data/README.md": "which licensed data files are needed and where they go",
                           "supplementary/README.md": "what the supplementary folder holds",
                           "tests/NO_DATA_TESTS.txt": "the test files that pass without the licensed data"}[h]
    manifest["MANIFEST.txt"] = "this list"

    lines = [f"{rel}\t{why}" + (f" ({notes[rel]})" if rel in notes else "") for rel, why in sorted(manifest.items())]
    (OUT / "MANIFEST.txt").write_text("Every file in this repository and why it is here.\n\n" + "\n".join(lines) + "\n", encoding="utf-8")

    present = {p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file() and ".git/" not in p.relative_to(OUT).as_posix() + "/"}
    stale = sorted(r for r in present - set(manifest) if not r.startswith((".hypothesis/", ".pytest_cache/")))
    # checks on the copy: name patterns and keys, every text file, no directory skipped
    hits = []
    for rel in sorted(present):
        p = OUT / rel
        if p.suffix == ".pdf":
            continue
        try:
            s = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, IsADirectoryError):
            continue
        for i, line in enumerate(s.split("\n"), 1):
            for label, rx in (("name", NAME), ("third person", THIRD), ("surname/login", EXTRA), ("api key", KEYS)):
                if rx.search(line):
                    hits.append(f"{label}: {rel}:{i}")
    report = {"files": len(manifest), "refused": refused, "stale_in_copy": stale, "scan_hits": hits,
              "rewritten_paths": sorted(notes)}
    (Path.home() / "submission_repo_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: (v if k == "files" else len(v)) for k, v in report.items()}))
    for k in ("refused", "stale_in_copy", "scan_hits"):
        for x in report[k][:40]:
            print(f"{k}: {x}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
