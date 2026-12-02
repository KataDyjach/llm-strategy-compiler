"""
reporting.py — run artefact writers for Stage 1.

Extracted from extract.py so that the orchestrator contains sequencing logic
only.  Every function here takes finished results and writes one artefact;
none performs extraction, retrieval, or analysis.

Artefacts written per run (all derived from the strategy_spec output path, so
the version tag propagates automatically):

    assessment_summary_v*.csv        per-field evidence status and quality
    consistency_issues_v*.csv        one row per detected consistency issue
    section_completeness_v*.csv      field status aggregated per specification section
    characteristic_coverage_v*.csv   per-characteristic resolution status
    config_v*.json                   pipeline configuration and environment
    run_metadata_v*.json             timing, tokens, field counts, diagnostics

Note on the module's role.  These files are outputs of a run and inputs to the
evaluation: the multi-run stability comparison and the ablation study read them
rather than the specification.  A defect here therefore does not crash a run,
it produces a wrong number in a results table, which is why the artefacts are
written deterministically (sorted keys, fixed column order) so that two runs
can be compared with a plain diff.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from pathlib import Path
from typing import Any, Optional

# Numeric SourceQuality → human-readable name, for the assessment CSV.
_QUALITY_NAME_MAP = {
    0: "INFERENCE", 1: "FOOTNOTE", 2: "BODY",
    3: "CAPTION", 4: "TABLE", 5: "EQUATION",
}

#: Fields Stage 2 consumes, transcribed from contract section 2.
#:
#: Criticality is defined by CONSUMPTION, not by a label in the schema: a field
#: is critical because the code generator reads it.  Keeping the definition in
#: one place means the reported criticality cannot drift from what Stage 2
#: actually requires, and amending Stage 2's inputs means amending the contract
#: and this set together.
#:
#: Consumers: the `consumed_by_stage2` column in the assessment summary, the
#: consumed-field counts in section completeness, and the blocker list, which
#: is the operational form of the contract's evidence gate (section 4).
CONSUMED_FIELDS: frozenset[str] = frozenset({
    # Data
    "data_specification.date_range_start",
    "data_specification.date_range_end",
    "data_specification.universe_rules",
    # Estimation
    "estimation_specification.model_type",
    "estimation_specification.strategy_family",
    "estimation_specification.estimation_window",
    "estimation_specification.min_training_periods",
    "estimation_specification.n_factors_K",
    "estimation_specification.intercept",
    "estimation_specification.factor_mean_spec",
    "estimation_specification.convergence_tol",
    "estimation_specification.max_iter",
    "estimation_specification.hyperparameters",
    # Return construction
    "return_construction_specification.return_type",
    "return_construction_specification.return_definition",
    "return_construction_specification.scaling_method",
    "return_construction_specification.scaling_floor",
    "return_construction_specification.hedging_approach",
    "return_construction_specification.prediction_horizon_months",
    # Portfolio construction
    "portfolio_construction_specification.signal_definition",
    "portfolio_construction_specification.formation_type",
    "portfolio_construction_specification.long_fraction",
    "portfolio_construction_specification.short_fraction",
    "portfolio_construction_specification.rebalancing_freq",
    "portfolio_construction_specification.weighting",
    "portfolio_construction_specification.portfolio_constraints",
    "portfolio_construction_specification.additional_constructions",
    # Evaluation
    "evaluation_specification.oos_window_type",
    "evaluation_specification.performance_metrics",
    "evaluation_specification.transaction_cost_bps",
    "evaluation_specification.benchmark",
})


def _sibling(output_path: Path, replacement: str, suffix: Optional[str] = None) -> Path:
    """Derive a sibling artefact path from the strategy_spec output path."""
    p = output_path.with_name(
        output_path.name.replace("strategy_spec", replacement)
    )
    return p.with_suffix(suffix) if suffix else p


def _status_name(assessment) -> str:
    """Lowercase EvidenceStatus name ('found', 'not_found', 'not_stated')."""
    return str(assessment.evidence_status).split(".")[-1].lower()


def _cited_source_types(field_evidence) -> str:
    """
    Semicolon-joined set of source types among the cited chunks.

    Reported ALONGSIDE the scalar source_quality rather than instead of it.
    source_quality is the maximum over cited chunks under a total order on
    SourceQuality, but that order is not defensible at every rank: an appendix
    table note may be more or less authoritative than body prose depending on
    the paper, so a field cited from both BODY and CAPTION reports CAPTION
    purely as an artefact of the ordinal.

    Listing every cited type removes the need for a total order rather than
    attempting to fix it by reordering the enum, which would change integer
    values already written into every historical artefact and break
    cross-version comparison.  Note that the confidence bucketing in
    provenance.py treats BODY and CAPTION as equivalent, so the questionable
    part of the ordering drives no decision, only this label.
    """
    if field_evidence is None:
        return "NONE"
    from llm_pipeline.stage1_extraction.provenance import (
        _element_type_to_source_quality,
    )
    names = {
        _QUALITY_NAME_MAP.get(
            int(_element_type_to_source_quality(e.element_type)), "?"
        )
        for e in field_evidence.retrieved
        if e.was_cited
    }
    return ";".join(sorted(names)) if names else "NONE"


def write_assessment_summary(result, output_path: Path) -> Path:
    """
    Write per-field evidence status, source quality, and citation counts.

    Rows are emitted in sorted field order so that two runs differ only where
    the extraction differs, which is what makes a plain diff between run
    families a valid comparison.
    """
    path = _sibling(output_path, "assessment_summary", ".csv")
    with path.open("w", newline="", encoding="utf-8") as csvf:
        writer = csv.writer(csvf)
        writer.writerow([
            "field_path", "evidence_status", "source_quality", "source_quality_name",
            "cited_source_types", "confidence", "retrieved_count", "cited_count",
            "evidence_complete", "consumed_by_stage2",
        ])
        for fp, fa in sorted(result.field_assessment.items()):
            fe = result.field_evidence.get(fp)
            retrieved_count = len(fe.retrieved) if fe else 0
            cited_count = sum(1 for e in fe.retrieved if e.was_cited) if fe else 0
            writer.writerow([
                fp,
                fa.evidence_status,
                int(fa.source_quality),
                _QUALITY_NAME_MAP.get(int(fa.source_quality), "?"),
                _cited_source_types(fe),
                fa.confidence,
                retrieved_count,
                cited_count,
                fa.evidence_complete,
                fp in CONSUMED_FIELDS,
            ])
    print(f"      AssessmentSummary : {path}")
    return path


def write_consistency_issues(result, output_path: Path) -> tuple[Path, int, int]:
    """
    Write one row per consistency issue.

    The `drives_repair` column records whether the issue entered the agentic
    repair target set.  Only ERROR issues do: a WARNING flags a value that is
    unusual but legitimate, and re-retrieving on one risks replacing a correct
    value.  Without the column a reader cannot tell which issues consumed
    retrieval iterations and which were reported only.

    Returns (path, n_issues, n_errors); the counts feed run_metadata.
    """
    path = _sibling(output_path, "consistency_issues", ".csv")
    with path.open("w", newline="", encoding="utf-8") as csvf:
        writer = csv.writer(csvf)
        writer.writerow(["code", "severity", "drives_repair", "fields", "description"])
        for ci in result.consistency_issues:
            writer.writerow([
                ci.code.value,
                ci.severity.value,
                ci.severity.value == "ERROR",
                "; ".join(ci.fields),
                ci.description,
            ])
    n_issues = len(result.consistency_issues)
    n_errors = sum(1 for ci in result.consistency_issues if ci.severity.value == "ERROR")
    print(f"      ConsistencyIssues : {path}  ({n_issues} issue(s), {n_errors} error(s))")
    return path, n_issues, n_errors


def write_section_completeness(result, output_path: Path) -> Path:
    """
    Aggregate field evidence status by specification section.

    Reported per section rather than as a single run-level score.  A single
    figure would collapse three things that must stay separate: sections
    differ in field count, papers differ in how many fields they render
    applicable, and the denominator would therefore vary with the document
    rather than with extraction quality, making the figure incomparable across
    papers.  A single score is also the number that would be optimised, and
    the cheapest way to raise it is to shrink the schema.

    FOUND, NOT_FOUND and NOT_STATED are counted separately.  NOT_FOUND means
    the field was targeted and remains absent, which is a pipeline gap;
    NOT_STATED means it was never targeted because the paper omits it, which
    is not.  Merging them would attribute the paper's silence to the pipeline.

    The consumed columns restrict the same counts to the fields Stage 2 reads,
    which is the figure that determines whether a backtest can be generated.
    """
    path = _sibling(output_path, "section_completeness", ".csv")
    sections: dict[str, dict[str, int]] = {}
    for fp, fa in result.field_assessment.items():
        section = fp.split(".")[0]
        row = sections.setdefault(section, {
            "n_fields": 0, "found": 0, "not_found": 0, "not_stated": 0,
            "consumed": 0, "consumed_found": 0,
        })
        row["n_fields"] += 1
        status = _status_name(fa)
        if status in ("found", "not_found", "not_stated"):
            row[status] += 1
        if fp in CONSUMED_FIELDS:
            row["consumed"] += 1
            if status == "found":
                row["consumed_found"] += 1

    with path.open("w", newline="", encoding="utf-8") as csvf:
        writer = csv.writer(csvf)
        writer.writerow([
            "section", "n_fields", "found", "not_found", "not_stated",
            "consumed", "consumed_found", "consumed_found_pct",
        ])
        for section in sorted(sections):
            r = sections[section]
            pct = (round(100.0 * r["consumed_found"] / r["consumed"], 1)
                   if r["consumed"] else "")
            writer.writerow([
                section, r["n_fields"], r["found"], r["not_found"],
                r["not_stated"], r["consumed"], r["consumed_found"], pct,
            ])
    print(f"      SectionCompletenes: {path}")
    return path


def write_characteristic_coverage(spec, output_path: Path) -> tuple[Path, dict[str, int]]:
    """
    Per-characteristic resolution status.

    Field-level rows cannot answer how many of the paper's signals were
    reconstructed, because one characteristic spans several fields.  This is
    the statistic a reader looks for first: of N characteristics, how many are
    fully specified, how many partially, how many unresolved.

    A null lookback_months is NOT counted as a gap.  Point-in-time attributes
    (coupon, rating, a balance-sheet ratio) have no aggregation window, so
    requiring one would misreport correct extractions as incomplete.  Only
    lag_months and the standardisation are required of every characteristic:
    every signal is lagged, and every signal must be placed on a scale before
    it enters estimation.

    Returns (path, counts) so the counts can be echoed into run_metadata.
    """
    path = _sibling(output_path, "characteristic_coverage", ".csv")
    chars = spec.characteristic_specification.characteristics
    counts = {"complete": 0, "partial": 0, "unresolved": 0, "total": len(chars)}

    with path.open("w", newline="", encoding="utf-8") as csvf:
        writer = csv.writer(csvf)
        writer.writerow([
            "name", "representation", "lookback_months", "lag_months",
            "derived_from", "has_formula", "status",
        ])
        for c in chars:
            has_lag = c.lag_months is not None
            has_scale = bool(getattr(c, "scale", None))
            if has_lag and has_scale:
                status = "complete"
            elif has_lag or has_scale:
                status = "partial"
            else:
                status = "unresolved"
            counts[status] += 1
            derived = getattr(c, "derived_from", None) or []
            writer.writerow([
                c.name,
                c.representation,
                c.lookback_months,
                c.lag_months,
                ";".join(derived),
                bool(getattr(c, "formula", None)),
                status,
            ])
    print(f"      CharacteristicCov : {path}  "
          f"({counts['complete']} complete, {counts['partial']} partial, "
          f"{counts['unresolved']} unresolved of {counts['total']})")
    return path, counts


def reconstruction_blockers(spec, result) -> list[str]:
    """
    Consumed fields that are null and were actively searched for.

    This is the operational form of the contract's evidence gate (section 4):
    a field Stage 2 must read, which the pipeline targeted and failed to
    resolve, blocks code generation.  NOT_STATED fields are excluded: the
    paper omits them, so Stage 2 supplies a documented default under contract
    section 3.3 rather than refusing to generate.

    Returned as a list rather than written to its own artefact so the caller
    can both print it and record it in run metadata, since the question it
    answers ("can Stage 2 run on this specification?") should be visible
    without opening a CSV.
    """
    blockers: list[str] = []
    for fp in sorted(CONSUMED_FIELDS):
        fa = result.field_assessment.get(fp)
        if fa is None:
            continue
        if _status_name(fa) == "not_found":
            blockers.append(fp)
    return blockers


def provenance_summary(result) -> dict[str, Any]:
    """
    Distribution of cited evidence across document element types.

    INTERPRETATION, which matters for how this is reported.  These counts
    describe where THIS PIPELINE found the methodology it used.  They are not
    an unbiased measurement of where papers state methodology, because a chunk
    can only be counted if it was retrieved, and retrieval is deliberately not
    neutral across element types: caption-targeted retrieval promotes tables,
    and footnote demotion downranks footnotes for scalar metadata fields.
    Both mechanisms bias precisely this distribution, and both are intentional.

    The consequence is concrete.  If a paper states its transaction-cost
    assumption only in a footnote and demotion keeps that footnote out of the
    retrieved set for the field, the footnote contributes zero here: the
    statistic cannot see evidence the retriever never surfaced.

    So report it as "of the evidence used, X% came from tables", never as
    "X% of methodology is stated in tables".  The stronger claim would require
    manual annotation of where each field is stated, independent of the
    pipeline, which is a separate labelling study.
    """
    counts: dict[str, int] = {}
    total = 0
    for fp in result.field_assessment:
        fe = result.field_evidence.get(fp)
        if fe is None:
            continue
        for name in _cited_source_types(fe).split(";"):
            if name == "NONE":
                continue
            counts[name] = counts.get(name, 0) + 1
            total += 1
    if total == 0:
        return {"cited_source_total": 0}
    out: dict[str, Any] = {"cited_source_total": total}
    for name in sorted(counts):
        out[f"cited_source_{name.lower()}_n"] = counts[name]
        out[f"cited_source_{name.lower()}_pct"] = round(100.0 * counts[name] / total, 1)
    return out


def retrieval_summary(result) -> dict[str, Any]:
    """
    Aggregate retrieval and citation counts across fields.

    The retrieved-to-cited ratio is the informative quantity: a high ratio
    means retrieval returns material the model does not use, which is the
    signal for over-retrieval, and it is comparable across runs because both
    terms are counts.

    Deliberately excludes any average of reranker scores.  Cross-encoder
    outputs are uncalibrated relevance logits whose scale depends on the
    query, so averaging them over field queries that differ in phrasing and
    specificity produces a number that cannot be interpreted or compared
    between runs.
    """
    retrieved_total = 0
    cited_total = 0
    n_fields = 0
    fields_with_no_citation = 0
    for fe in result.field_evidence.values():
        n_fields += 1
        r = len(fe.retrieved)
        c = sum(1 for e in fe.retrieved if e.was_cited)
        retrieved_total += r
        cited_total += c
        if c == 0:
            fields_with_no_citation += 1
    if n_fields == 0:
        return {}
    return {
        "retrieval_fields": n_fields,
        "retrieval_mean_retrieved": round(retrieved_total / n_fields, 2),
        "retrieval_mean_cited": round(cited_total / n_fields, 2),
        "retrieval_cited_fraction": (
            round(cited_total / retrieved_total, 4) if retrieved_total else 0.0
        ),
        "retrieval_fields_uncited": fields_with_no_citation,
    }


def _sha256(path: Path) -> Optional[str]:
    """SHA-256 of a file, or None if it does not exist."""
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def environment_manifest(pdf_path: Path) -> dict[str, Any]:
    """
    Record the environment that actually ran, as distinct from the configuration
    that was requested.

    config records intent (which model, which retrieval mode); this records what
    the run was executed against.

    The chunk-cache hash is the critical entry: chunk indices are the identifiers
    every provenance and attribution record cites, so two runs are comparable at
    evidence level only if built on the same parse.  The failure this records is
    document identity, not model randomness: a parse of the main paper alone
    (207 chunks) in place of the paper plus appendix (275) is otherwise
    invisible in the artifacts.  Library versions matter at one
    remove, since a Docling upgrade changes chunk boundaries without changing any
    file here.

    Mirrors the run-manifest obligation the contract (5.5) places on Stage 2.
    """
    from importlib.metadata import PackageNotFoundError, version

    def _pkg_version(name: str) -> Optional[str]:
        try:
            return version(name)
        except PackageNotFoundError:
            return None
        except Exception:
            return None

    # Source identity.  Without it, "identical code across the family" is an
    # operator claim rather than a recorded fact, and a stability figure rests
    # on it.  The dirty flag matters as much as the hash: a commit id says
    # nothing if the working tree had uncommitted edits when the run started.
    commit, dirty = None, None
    try:
        import subprocess
        root = Path(__file__).resolve().parents[2]
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
            text=True, timeout=5,
        ).stdout.strip() or None
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True,
            text=True, timeout=5,
        ).stdout.strip())
    except Exception:
        pass  # not a git checkout, or git unavailable

    cache_path = pdf_path.with_suffix(pdf_path.suffix + ".chunks.json")
    cache_version = None
    if cache_path.exists():
        try:
            cache_version = json.loads(
                cache_path.read_text(encoding="utf-8")
            ).get("version")
        except Exception:
            cache_version = None

    return {
        "pdf_sha256": _sha256(pdf_path),
        "chunks_cache_file": cache_path.name if cache_path.exists() else None,
        "chunks_cache_sha256": _sha256(cache_path),
        "chunks_cache_version": cache_version,
        "git_commit": commit,
        "git_dirty": dirty,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": {
            name: _pkg_version(name)
            for name in (
                "docling", "docling-core", "anthropic", "chromadb",
                "rank-bm25", "sentence-transformers", "transformers",
                "pydantic", "numpy",
            )
        },
    }


def write_config(output_path: Path, config_data: dict[str, Any]) -> Path:
    """Write the pipeline configuration snapshot for reproducibility."""
    path = _sibling(output_path, "config")
    path.write_text(json.dumps(config_data, indent=2), encoding="utf-8")
    print(f"      Config            : {path}")
    return path


def write_run_metadata(output_path: Path, metadata: dict[str, Any]) -> Path:
    """Write timing, token usage, and field-count metadata for the run."""
    path = _sibling(output_path, "run_metadata")
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"      RunMetadata       : {path}")
    return path
