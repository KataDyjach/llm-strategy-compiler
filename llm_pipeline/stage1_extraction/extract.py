"""
Stage 1: Document Understanding and Extraction.

Parses the source strategy PDF with Docling (layout-aware), chunks the
document preserving section metadata, retrieves the most relevant chunks
for each schema section using hybrid RRF retrieval, and calls the Claude
API with a Structured Chain-of-Thought prompt to extract a schema-validated
JSON intermediate representation.

Design: 
  - Docling: typed element sequence (text / equation / table / caption)
    with parent section metadata, enabling query-type-aware retrieval.
  - Multi-query retrieval: three to five semantically distinct query
    variants per schema field (domain terminology / positional language /
    mathematical notation / completeness targeting), pooled and deduplicated
    before injection.
  - Hybrid RRF retrieval: BM25 sparse keyword retrieval and dense semantic
    retrieval (BAAI/bge-base-en-v1.5 embeddings in Chroma) are run
    independently per query; ranked outputs are fused via Reciprocal Rank
    Fusion (k=60), computing combined scores as sum of 1/(k + rank) across
    both retrievers. BM25-only retrieve_chunks is retained for ablation.
  - SCoT prompting: each extracted value is grounded in its
    computational role before being committed.
  - Pydantic validation: output is parsed into StrategySpec; type
    errors and missing required fields raise at parse time.

Usage
-----
    cd llm-strategy-compiler
    conda activate llm-compiler
    python -m llm_pipeline.stage1_extraction.extract \\
        --pdf papers/kelly_palhares_pruitt_2023.pdf \\
        --output results/stage1/strategy_spec.json

Environment
-----------
    ANTHROPIC_API_KEY

Dependencies (add to conda env)
--------------------------------
    pip install docling rank-bm25 anthropic chromadb sentence-transformers
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from llm_pipeline.stage1_extraction.consistency import (
    ConsistencyChecker,
)

from llm_pipeline.stage1_extraction.reporting import (
    write_assessment_summary,
    write_config,
    write_consistency_issues,
    write_run_metadata,
    write_section_completeness,
    write_characteristic_coverage,
    reconstruction_blockers,
    provenance_summary,
    retrieval_summary,
    environment_manifest,
)
from llm_pipeline.stage1_extraction.queries import (  # noqa: F401
    FIELD_FALLBACK_QUERIES,
    SECTION_QUERIES,
    _FOOTNOTE_WEIGHT_SCALAR,
    _LOOKBACK_REQUIRED_KEYWORDS,
    _SCALAR_METADATA_FIELDS,
)
from llm_pipeline.stage1_extraction.chunking import (  # noqa: F401
    CACHE_VERSION,
    Chunk,
    _chunks_to_dicts,
    _collapse,
    _dicts_to_chunks,
    _fallback_parse,
    _infer_chunk_type,
    merge_adjacent_same_section,
    parse_pdf,
    parse_pdf_cached,
    ParserCallable,
)
from llm_pipeline.stage1_extraction.retrieval import (  # noqa: F401
    CAPTION_BODY_WINDOW,
    CAPTION_TARGETED_SECTIONS,
    CrossEncoderReranker,
    DENSE_CANDIDATES,
    DENSE_MODEL,
    DenseIndex,
    RERANKER_CANDIDATES,
    RERANKER_MODEL,
    RRF_K,
    TOP_CAPTIONS_PER_QUERY,
    TOP_K_PER_QUERY,
    _retrieve_for_fields,
    _tokenise,
    build_bm25_index,
    build_caption_index,
    build_dense_index,
    build_reranker,
    retrieve_by_caption,
    retrieve_chunks,
    retrieve_chunks_dense,
    retrieve_chunks_hybrid,
    run_evidence_sweep,
)
from llm_pipeline.stage1_extraction.prompts import (  # noqa: F401
    FOCUSED_SYSTEM,
    MAX_CHUNK_CHARS,
    SCOT_SYSTEM,
    SCOT_USER_TEMPLATE,
    assemble_context,
    build_focused_prompt,
    call_claude,
    LLMCallable,
    extract_json_block,
)
from llm_pipeline.stage1_extraction.provenance import (  # noqa: F401
    ProvenanceTracker,
    _FIELD_TOKEN_TO_SECTION,
    _ISO_DATE_RE,
    _LAG_CONTEXT_RE,
    _MONTH_VARIANTS,
    _NUMBER_WORDS,
    _assess_field,
    _chunk_to_supporting_evidence,
    _determine_was_cited,
    _element_type_to_source_quality,
    _months_value_variants,
    _months_was_cited,
    _value_match_variants,
    build_extraction_result,
)
from llm_pipeline.stage1_extraction.agentic import (  # noqa: F401
    _diff_specs,
    _diff_specs_structured,
    check_coverage,
    merge_partial_result,
    run_agentic_loop,
    validate_spec,
)
from llm_pipeline.stage1_extraction.schema import (
    EvidenceStatus,
    StrategySpec,
)


                       # stale .chunks.json caches are automatically invalidated.
                       # v1 → v2: formula enrichment enabled (LaTeX instead of
                       # Unicode); tables exported as Markdown grids.

                        # Raised from 800: the merged characteristic-table block (caption + items 1-15
                        # + items 16-29 ≈ 1390-1520 chars) exceeded the old limit, cutting
                        # the context at ~item 13-14 and hiding Profitability change,
                        # Bond skewness, and Value-at-risk from the LLM entirely.

# Hybrid RRF constants

# Cross-encoder reranker (optional, between RRF fusion and LLM context injection)

# Caption-targeted table retrieval
# Sections listed here receive an additional pass that finds table captions
# relevant to the section queries, then injects those tables' body chunks
# directly — bypassing RRF scoring, which under-ranks tables relative to prose.


# Maps check_coverage field tokens to their schema section names.
# Used by ProvenanceTracker to associate agentic-loop targeted chunks with fields.

# Maps schema section names to their scalar field names.
# Used by build_extraction_result to enumerate fields for provenance records.


# Month number → prose name variants, for expanding ISO dates into the forms
# papers actually print.  Includes full names and common abbreviations.


# Word forms for small numbers, used in prose window statements ("five-year
# change", "six-month momentum").


# Signal-timing vocabulary for lag citations.  Word-boundary matched:
# r'\blag' catches lag / lagged / lags / lagging but not 'flag' or 'flagged'.
# Deliberately class-level (any quant paper stating a lag convention uses
# these words) and deliberately short: broader terms like 'prior' or 'before'
# co-occur with unrelated month phrases too often.


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

@dataclass
class RunState:
    """
    Mutable state threaded through the Stage 1 pipeline functions.

    Introduced in the v36 refactor so each stage takes and returns a single
    object rather than a long parameter list.  Holds only pipeline artefacts;
    configuration stays in main's arguments.
    """

    # Retrieval artefacts
    chunks: list = field(default_factory=list)
    bm25: Any = None
    dense_index: Any = None
    section_chunks: dict = field(default_factory=dict)
    context: str = ""
    tracker: Any = None

    # Extraction artefacts
    spec: Any = None
    run_citations: dict = field(default_factory=dict)
    agent_trace: Any = None
    consistency_issues: list = field(default_factory=list)
    result: Any = None

    # Accounting
    usage_accumulator: list = field(default_factory=list)
    artefact_paths: dict = field(default_factory=dict)
    field_counts: dict = field(default_factory=dict)
    char_pass_summary: dict = field(default_factory=dict)


def _resolve_retrieval_mode(
    bm25_only: bool, dense_only: bool, rerank: bool
) -> tuple[str, str]:
    """Return (machine tag, human label) for the active retrieval configuration."""
    if bm25_only:
        return "bm25_only", "BM25-only (ablation)"
    if dense_only:
        return "dense_only", f"Dense-only (ablation, {DENSE_MODEL})"
    if rerank:
        return ("hybrid_rrf_rerank",
                f"Hybrid RRF (BM25 + dense) + cross-encoder reranker ({RERANKER_MODEL})")
    return "hybrid_rrf", "Hybrid RRF (BM25 + dense)"


def run_retrieval(
    st: RunState,
    pdf_path: Path,
    top_k: int,
    bm25_only: bool,
    dense_only: bool,
    rerank: bool,
    force_reparse: bool,
    parser: ParserCallable = parse_pdf_cached,
    table_notes: bool = True,
) -> RunState:
    """
    Steps 1-3: parse the PDF, build retrieval indices, and run multi-query
    retrieval per schema section (with caption-targeted augmentation).
    Populates chunks, indices, section_chunks, context, and the tracker.

    `parser` is a PORT, as `llm` is in run_extraction.  The default is the
    cached Docling parse, so behaviour is unchanged, but accepting the callable
    means the retrieval path can be exercised without Docling installed and
    without a real PDF.  With both ports in place the whole pipeline is
    reachable in a test with no external dependency at all.
    """
    st.chunks = parser(pdf_path, force_reparse=force_reparse)

    print(f"\n[2/5] Building retrieval index over {len(st.chunks)} chunks...")
    if not dense_only:
        st.bm25 = build_bm25_index(st.chunks)
        print("      BM25 index built.")
    if not bm25_only:
        st.dense_index = build_dense_index(st.chunks)

    reranker_obj = None
    if rerank and not bm25_only and not dense_only:
        reranker_obj = build_reranker()

    caption_index = build_caption_index(st.chunks, include_notes=table_notes)
    n_notes = sum(
        1 for body in caption_index.values()
        for c in body if c.chunk_type == "footnote" or c.doc_item_type == "footnote"
    )
    print(f"      Caption index built ({len(caption_index)} caption→body mappings, "
          f"{n_notes} table note(s) attached).")

    if bm25_only:
        print(f"\n[3/5] Multi-query BM25 retrieval ({top_k} chunks per section)...")
    elif dense_only:
        print(f"\n[3/5] Multi-query dense-only retrieval ({top_k} chunks per section)...")
    elif reranker_obj:
        print(
            f"\n[3/5] Multi-query hybrid RRF retrieval "
            f"({RERANKER_CANDIDATES} candidates → rerank → {top_k} chunks per section, "
            f"k={RRF_K}) + caption-targeted augmentation..."
        )
    else:
        print(
            f"\n[3/5] Multi-query hybrid RRF retrieval "
            f"({top_k} chunks per section, k={RRF_K}) + caption-targeted augmentation..."
        )

    all_caption_labels: dict[int, str] = {}
    for section, queries in SECTION_QUERIES.items():
        if bm25_only:
            retrieved = retrieve_chunks(st.bm25, st.chunks, queries, top_k=top_k)
        elif dense_only:
            retrieved = retrieve_chunks_dense(st.dense_index, st.chunks, queries, top_k=top_k)
        else:
            candidates_k = RERANKER_CANDIDATES if reranker_obj else top_k
            retrieved = retrieve_chunks_hybrid(
                st.bm25, st.dense_index, st.chunks, queries, top_k=candidates_k
            )
            if reranker_obj:
                retrieved = reranker_obj.rerank(retrieved, queries, top_k=top_k)

        if section in CAPTION_TARGETED_SECTIONS and caption_index:
            cap_chunks, cap_labels = retrieve_by_caption(st.chunks, caption_index, queries)
            all_caption_labels.update(cap_labels)
            existing = {c.index for c in retrieved}
            new_cap = [c for c in cap_chunks if c.index not in existing]
            if new_cap:
                combined = sorted(retrieved + new_cap, key=lambda c: c.index)
                retrieved = merge_adjacent_same_section(combined)
                print(
                    f"      {section:45s}  {len(retrieved):3d} chunks "
                    f"(+{len(new_cap)} from caption-targeted retrieval)"
                )
            else:
                print(f"      {section:45s}  {len(retrieved):3d} chunks")
        else:
            print(f"      {section:45s}  {len(retrieved):3d} chunks")

        st.section_chunks[section] = retrieved

    st.context = assemble_context(st.section_chunks, caption_labels=all_caption_labels)
    st.tracker = ProvenanceTracker()
    st.tracker.record_section_chunks(st.section_chunks)
    return st


def run_extraction(
    st: RunState,
    pdf_path: Path,
    output_path: Path,
    model: str,
    citation: Optional[str],
    save_raw: bool,
    llm: LLMCallable = call_claude,
) -> RunState:
    """
    Steps 4-5: call the model with the SCoT prompt, then parse and validate
    its JSON.  Separates the reported citations object from the spec
    before validation, since citations are not part of StrategySpec.

    The `llm` parameter is a PORT.  The default is the live Anthropic client;
    accepting the callable rather than importing it means the extraction core
    can be exercised without network access: a stub returning a fixed response
    drives the whole pipeline in a test, so end-to-end wiring is tested without
    a paid API call.
    """
    print(f"\n[4/5] Calling {model} (SCoT extraction)...")
    source_description = f"PDF: {pdf_path.name}"
    if citation:
        source_description += (
            f"\nCitation: {citation}"
            "\nIMPORTANT: Use the citation string above verbatim as the value of"
            " source_paper in the JSON output. Do not modify it."
        )
    else:
        source_description += (
            "\nExtract the full citation (authors, year, title, journal) from the"
            " document and use it as the value of source_paper."
        )
    user_prompt = SCOT_USER_TEMPLATE.format(
        source_description=source_description,
        context=st.context,
    )

    llm_response = llm(
        system=SCOT_SYSTEM,
        user=user_prompt,
        model=model,
        max_tokens=64000,
        usage_accumulator=st.usage_accumulator,
    )

    if save_raw:
        raw_path = output_path.with_suffix(".txt")
        raw_path.write_text(llm_response, encoding="utf-8")
        print(f"      Raw LLM response saved to: {raw_path}")

    print("\n[5/5] Parsing JSON and validating schema...")
    try:
        data = extract_json_block(llm_response)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"\n[ERROR] JSON extraction failed: {exc}")
        if save_raw:
            print(f"        Inspect: {output_path.parent / 'llm_raw_response.txt'}")
        raise

    for fp, ids in (data.pop("citations", {}) or {}).items():
        if isinstance(ids, list):
            st.run_citations[fp] = ids

    st.spec = validate_spec(data)
    # Write the validated spec before the repair loop, so the file holds at
    # least the single-pass result even if the loop is interrupted.
    output_path.write_text(st.spec.model_dump_json(indent=2), encoding="utf-8")
    return st


def run_agentic(
    st: RunState,
    output_path: Path,
    model: str,
    agentic: bool,
    agentic_max_iter: int,
    top_k: int,
    llm: LLMCallable = call_claude,
) -> RunState:
    """
    Step 5b: targeted fallback retrieval and focused re-extraction.

    `llm` is the same port as in run_extraction; see that docstring.
    """
    if not agentic:
        return st
    st.spec, st.agent_trace = run_agentic_loop(
        spec=st.spec,
        chunks=st.chunks,
        bm25=st.bm25,
        dense_index=st.dense_index,
        model=model,
        max_iter=agentic_max_iter,
        top_k=top_k,
        tracker=st.tracker,
        usage_accumulator=st.usage_accumulator,
        citations_accumulator=st.run_citations,
        llm=llm,
    )
    output_path.write_text(st.spec.model_dump_json(indent=2), encoding="utf-8")
    return st


def run_char_pass_step(
    st: RunState,
    output_path: Path,
    model: str,
    char_pass: bool,
    top_k: int,
    llm: LLMCallable = call_claude,
) -> RunState:
    """
    Step 5b': per-characteristic definition pass.

    Runs after the agentic loop so that the loop's cheaper repairs land
    first; targets only characteristics still carrying null definition
    fields.  Disabled by --no-char-pass (the ablation condition).
    """
    if not char_pass or st.spec is None:
        return st
    from llm_pipeline.stage1_extraction.char_pass import run_char_pass
    st.spec, st.char_pass_summary = run_char_pass(
        spec=st.spec,
        chunks=st.chunks,
        bm25=st.bm25,
        dense_index=st.dense_index,
        model=model,
        top_k=top_k,
        tracker=st.tracker,
        usage_accumulator=st.usage_accumulator,
        citations_accumulator=st.run_citations,
        llm=llm,
    )
    output_path.write_text(st.spec.model_dump_json(indent=2), encoding="utf-8")
    return st


def run_evidence_and_consistency(st: RunState, top_k: int) -> RunState:
    """
    Step 5c plus the final consistency pass: unconditional evidence retrieval
    for scalar metadata fields (so the conflict detector sees the full
    candidate set), then the consistency rules.
    """
    n_sweep = run_evidence_sweep(
        tracker=st.tracker,
        chunks=st.chunks,
        bm25=st.bm25,
        dense_index=st.dense_index,
        top_k=top_k,
    )
    print(f"\n[EVIDENCE SWEEP] Recorded {n_sweep} chunks across "
          f"{len(_SCALAR_METADATA_FIELDS)} scalar metadata fields.")

    st.consistency_issues = ConsistencyChecker().run(st.spec)
    if st.consistency_issues:
        codes = [i.code.value for i in st.consistency_issues]
        severities = [i.severity.value for i in st.consistency_issues]
        print(f"\n[CONSISTENCY] {len(st.consistency_issues)} issue(s) detected: "
              f"{list(zip(codes, severities))}")
    else:
        print("\n[CONSISTENCY] No issues detected.")
    return st


def run_provenance(st: RunState, pipeline_version: str) -> RunState:
    """Build the ExtractionResult (field evidence, assessment, conflicts)."""
    print("\n[PROVENANCE] Building ExtractionResult (field evidence + assessment)...")
    st.result = build_extraction_result(
        st.spec, st.tracker,
        pipeline_version=pipeline_version,
        agent_trace=st.agent_trace,
        consistency_issues=st.consistency_issues,
    )
    return st


def run_attribution(st: RunState, output_path: Path, use_nli: bool) -> RunState:
    """
    Semantic attribution: verify the model-reported citations, write
    the calibration sheet, and produce the enforced spec.  The extracted spec
    is never mutated; enforcement writes a separate artefact.
    """
    from llm_pipeline.stage1_extraction.attribution import (
        NLIScorer, apply_enforcement, build_citation_report, make_calibration_sheet,
        synthetic_negative_check, verification_coverage,
    )
    from collections import Counter as _Counter

    print(f"\n[ATTRIBUTION] {len(st.run_citations)} field citations reported by the model.")
    citations_path = output_path.with_name(
        output_path.name.replace("strategy_spec", "citations")
    )
    citations_path.write_text(json.dumps(st.run_citations, indent=2), encoding="utf-8")
    print(f"[ATTRIBUTION] Raw citations saved: {citations_path}")

    nli_scorer = NLIScorer() if use_nli else None
    st.result.citation_report = build_citation_report(
        st.run_citations, st.spec, st.chunks, nli=nli_scorer,
    )
    verdicts = _Counter(r.verdict for r in st.result.citation_report)
    n_enforce = sum(1 for r in st.result.citation_report if r.would_enforce)
    print(f"[ATTRIBUTION] Verdicts: {dict(verdicts)} | would_enforce (report-only): {n_enforce}")
    _cov = verification_coverage(st.result.citation_report)
    print(f"[ATTRIBUTION] Verification coverage: "
          f"{_cov['records_with_claim_template']}/{_cov['records_total']} records have a "
          f"claim template ({_cov['verification_coverage']:.1%})")
    st.artefact_paths["verification_coverage"] = _cov
    _neg = synthetic_negative_check(st.spec, st.chunks, nli=nli_scorer)
    if _neg["pairs_tested"]:
        print(f"[ATTRIBUTION] Synthetic negatives: {_neg['false_positives']}/"
              f"{_neg['pairs_tested']} false positives "
              f"({_neg['false_positive_rate']:.1%})")
    st.artefact_paths["synthetic_negatives"] = _neg

    sheet_path = output_path.with_name(
        output_path.name.replace("strategy_spec", "calibration_sheet").replace(".json", ".md")
    )
    n_items = make_calibration_sheet(st.result.citation_report, st.chunks, sheet_path)
    print(f"[ATTRIBUTION] Calibration sheet ({n_items} DISAGREE items): {sheet_path}")

    enforced_spec, n_enforced = apply_enforcement(st.spec, st.result.citation_report)
    enforced_path = output_path.with_name(
        output_path.name.replace(".json", "_enforced.json")
    )
    enforced_path.write_text(enforced_spec.model_dump_json(indent=2), encoding="utf-8")
    print(f"[ATTRIBUTION] Enforcement: {n_enforced} field(s) nulled in {enforced_path.name} "
          f"(extracted spec unchanged)")

    st.artefact_paths["citations"] = citations_path
    st.artefact_paths["calibration_sheet"] = sheet_path
    st.artefact_paths["enforced"] = enforced_path
    return st


def write_outputs(
    st: RunState,
    output_path: Path,
    pdf_path: Path,
    pipeline_version: str,
    model: str,
    retrieval_mode: str,
    top_k: int,
    rerank: bool,
    agentic: bool,
    agentic_max_iter: int,
    run_start: float,
    table_notes: bool = True,
    char_pass: bool = True,
) -> RunState:
    """Write the ExtractionResult and all run artefacts; record their paths."""
    import time as _time

    result_path = output_path.with_name(
        output_path.name.replace("strategy_spec", "extraction_result")
    )
    result_path.write_text(st.result.model_dump_json(indent=2), encoding="utf-8")
    print(f"      ExtractionResult  : {result_path}")

    counts = {
        "n_evidence": len(st.result.field_evidence),
        "n_found": sum(1 for fa in st.result.field_assessment.values()
                       if fa.evidence_status == EvidenceStatus.FOUND),
        "n_not_found": sum(1 for fa in st.result.field_assessment.values()
                           if fa.evidence_status == EvidenceStatus.NOT_FOUND),
        "n_not_stated": sum(1 for fa in st.result.field_assessment.values()
                            if fa.evidence_status == EvidenceStatus.NOT_STATED),
    }
    st.field_counts = counts
    print(f"      Fields tracked    : {counts['n_evidence']}")
    print(f"      FOUND             : {counts['n_found']}")
    print(f"      NOT_FOUND         : {counts['n_not_found']}  (targeted, still null)")
    print(f"      NOT_STATED        : {counts['n_not_stated']}  (not targeted; paper omits)")

    summary_path = write_assessment_summary(st.result, output_path)
    consistency_path, n_issues, n_errors = write_consistency_issues(st.result, output_path)
    completeness_path = write_section_completeness(st.result, output_path)
    charcov_path, char_counts = write_characteristic_coverage(st.spec, output_path)

    # Reconstruction blockers: consumed fields that were targeted and remain
    # null.  Printed as well as recorded, because "can Stage 2 run on this
    # specification?" should be answerable without opening a CSV.
    blockers = reconstruction_blockers(st.spec, st.result)
    if blockers:
        print(f"      BLOCKERS          : {len(blockers)} consumed field(s) unresolved")
        for fp in blockers:
            print(f"                          - {fp}")
    else:
        print("      BLOCKERS          : none (all consumed fields resolved or unstated)")

    config_path = write_config(output_path, {
        "pipeline_version": pipeline_version,
        "model": model,
        "retrieval_mode": retrieval_mode,
        "retrieval_top_k": top_k,
        "dense_model": DENSE_MODEL,
        "reranker_model": RERANKER_MODEL if rerank else None,
        "reranker_candidates": RERANKER_CANDIDATES if rerank else None,
        "rrf_k": RRF_K,
        "chunker_tokenizer": "BAAI/bge-small-en-v1.5",
        "chunker_max_tokens": 256,
        "agentic_enabled": agentic,
        "agentic_max_iter": agentic_max_iter if agentic else None,
        "table_notes_association": table_notes,
        "char_pass": char_pass,
        "char_pass_fields_filled": (
            st.char_pass_summary.get("fields_filled") if char_pass else None
        ),
        "pdf": str(pdf_path.name),
        "schema_version": pipeline_version,
        # Realised environment, as opposed to requested configuration.  The
        # chunk-cache hash is the critical entry: Docling's parse is
        # non-deterministic, so two runs sharing a version tag may have been
        # built on different chunk sets, and chunk indices are what every
        # provenance and attribution record cites.
        "environment": environment_manifest(pdf_path),
    })

    run_end = _time.monotonic()
    total_in = sum(u["input_tokens"] for u in st.usage_accumulator)
    total_out = sum(u["output_tokens"] for u in st.usage_accumulator)
    metadata_path = write_run_metadata(output_path, {
        "pipeline_version": pipeline_version,
        "extraction_timestamp": st.result.extraction_timestamp,
        "pdf": str(pdf_path.name),
        "model": model,
        "retrieval_mode": retrieval_mode,
        "retrieval_top_k": top_k,
        "n_chunks_total": len(st.chunks),
        # Document coverage: how much of the paper reached the model at
        # all.  Separates "never retrieved" from "retrieved but misread".
        **{f"doc_coverage_{k}": v
           for k, v in st.tracker.document_coverage(len(st.chunks)).items()
           if k != "chunks_never_retrieved"},
        # Verification coverage: how many attributed records are
        # verifiable at all, as distinct from how many were verified.
        **{f"attr_{k}": v
           for k, v in (st.artefact_paths.get("verification_coverage") or {}).items()},
        # Synthetic-negative false-positive rate: measured without
        # human adjudication, so it is comparable across every run.
        **{f"attr_synthneg_{k}": v
           for k, v in (st.artefact_paths.get("synthetic_negatives") or {}).items()
           if k != "false_positive_detail"},
        "agentic_enabled": agentic,
        "agentic_iterations_run": st.agent_trace.total_iterations if st.agent_trace else 0,
        "agentic_fields_repaired": st.agent_trace.total_fields_repaired if st.agent_trace else 0,
        "n_fields_total": counts["n_evidence"],
        "n_fields_found": counts["n_found"],
        "n_fields_not_found": counts["n_not_found"],
        "n_fields_not_stated": counts["n_not_stated"],
        "n_consistency_issues": n_issues,
        "n_consistency_errors": n_errors,
        # Characteristic-level resolution: the statistic a reader looks for
        # first, and one that field-level counts cannot express because a
        # characteristic spans several fields.
        "n_characteristics": char_counts["total"],
        "n_characteristics_complete": char_counts["complete"],
        "n_characteristics_partial": char_counts["partial"],
        "n_characteristics_unresolved": char_counts["unresolved"],
        # Contract section 4 evidence gate, in operational form.
        "n_reconstruction_blockers": len(blockers),
        "reconstruction_blockers": blockers,
        # Where the evidence the pipeline USED came from.  Conditioned on
        # retrieval, so not a measurement of where papers state methodology.
        **provenance_summary(st.result),
        # Retrieval yield.  No reranker-score averages: cross-encoder logits
        # are uncalibrated across queries.
        **retrieval_summary(st.result),
        "n_llm_calls": len(st.usage_accumulator),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_tokens": total_in + total_out,
        "wall_time_seconds": round(run_end - run_start, 1),
    })

    st.artefact_paths.update({
        "result": result_path,
        "assessment_summary": summary_path,
        "consistency_issues": consistency_path,
        "section_completeness": completeness_path,
        "characteristic_coverage": charcov_path,
        "blockers": blockers,
        "config": config_path,
        "run_metadata": metadata_path,
        "tokens_in": total_in,
        "tokens_out": total_out,
        "wall_time": round(run_end - run_start, 1),
    })
    return st


def print_summary(st: RunState, output_path: Path, save_raw: bool) -> None:
    """Print the end-of-run summary block."""
    p = st.artefact_paths
    spec = st.spec
    print()
    print("=" * 62)
    print("EXTRACTION COMPLETE")
    print("=" * 62)
    print(f"  Strategy           : {spec.strategy_name}")
    print(f"  Source             : {spec.source_paper}")
    print(f"  Characteristics    : {spec.characteristic_specification.n_characteristics}")
    print(f"  K (factors)        : {spec.estimation_specification.n_factors_K}")
    print(f"  Return type        : {spec.return_construction_specification.return_type}")
    print(f"  Scaling            : {spec.return_construction_specification.scaling_method}")
    print(f"  Portfolio          : {spec.portfolio_construction_specification.formation_type}")
    print(f"  StrategySpec       : {output_path}")
    print(f"  SCoT trace         : {output_path.with_suffix('.txt') if save_raw else 'disabled'}")
    print(f"  ExtractionResult   : {p.get('result')}")
    print(f"  AssessmentSummary  : {p.get('assessment_summary')}")
    print(f"  ConsistencyIssues  : {p.get('consistency_issues')}")
    print(f"  Config             : {p.get('config')}")
    print(f"  RunMetadata        : {p.get('run_metadata')}")
    print(f"  Tokens (in/out)    : {p.get('tokens_in', 0):,} / {p.get('tokens_out', 0):,}")
    print(f"  Wall time          : {p.get('wall_time', 0):.1f}s")
    print("=" * 62)


def main(
    pdf_path: Path,
    output_path: Path,
    model: str = "claude-sonnet-4-6",
    top_k: int = TOP_K_PER_QUERY,
    save_raw: bool = True,
    bm25_only: bool = False,
    dense_only: bool = False,
    citation: Optional[str] = None,
    force_reparse: bool = False,
    rerank: bool = False,
    agentic: bool = True,
    agentic_max_iter: int = 3,
    use_nli: bool = True,
    table_notes: bool = True,
    char_pass: bool = True,
) -> StrategySpec:
    """
    Run the full Stage 1 extraction pipeline.

    Parameters
    ----------
    pdf_path          : Path to the source strategy PDF.
    output_path       : Where to write strategy_spec.json.
    model             : Claude model string.
    top_k             : Chunks selected per section after RRF fusion.
    save_raw          : If True, also write the raw LLM response for inspection.
    bm25_only         : If True, use BM25-only retrieval (ablation baseline).
                        Mutually exclusive with dense_only.
    dense_only        : If True, use dense-only retrieval (ablation baseline).
                        Mutually exclusive with bm25_only.
    citation          : Optional full citation string for the source_paper field.
                        If provided, the LLM is instructed to use it verbatim.
                        If omitted, the LLM extracts the citation from the document.
    force_reparse     : If True, re-run Docling even if a .chunks.json cache exists.
                        Use when upgrading Docling or changing HybridChunker settings.
    rerank            : If True, apply BAAI/bge-reranker-large cross-encoder after
                        RRF fusion. RRF fetches RERANKER_CANDIDATES chunks per section;
                        the reranker selects the final top_k. Ignored when bm25_only
                        or dense_only is True.
    agentic           : If True (default), run the agentic coverage loop after the
                        initial extraction. The loop identifies null or low-confidence
                        fields and runs targeted fallback retrieval + re-extraction.
                        Set to False for ablation conditions that test single-pass
                        extraction only.
    agentic_max_iter  : Maximum iterations for the agentic coverage loop (default 3).

    Returns
    -------
    Validated StrategySpec instance.
    """
    import time as _time

    if bm25_only and dense_only:
        raise ValueError("--bm25-only and --dense-only are mutually exclusive.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_start = _time.monotonic()
    retrieval_mode, retrieval_mode_label = _resolve_retrieval_mode(
        bm25_only, dense_only, rerank
    )
    pipeline_version = output_path.stem.replace("strategy_spec_", "") or "v25"

    print("=" * 62)
    print("Stage 1  |  Document Extraction  |  PDF → JSON IR")
    print(f"Retrieval: {retrieval_mode_label}")
    print("=" * 62)

    st = RunState()
    st = run_retrieval(st, pdf_path, top_k, bm25_only, dense_only, rerank,
                       force_reparse, table_notes=table_notes)
    st = run_extraction(st, pdf_path, output_path, model, citation, save_raw)
    st = run_agentic(st, output_path, model, agentic, agentic_max_iter, top_k)
    st = run_char_pass_step(st, output_path, model, char_pass, top_k)
    st = run_evidence_and_consistency(st, top_k)
    st = run_provenance(st, pipeline_version)
    st = run_attribution(st, output_path, use_nli)
    st = write_outputs(
        st, output_path, pdf_path, pipeline_version, model, retrieval_mode,
        top_k, rerank, agentic, agentic_max_iter, run_start,
        table_notes=table_notes,
        char_pass=char_pass,
    )
    print_summary(st, output_path, save_raw)
    return st.spec




# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage 1: Extract strategy spec from PDF into JSON IR."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=PROJECT_ROOT / "papers" / "kelly_palhares_pruitt_2023.pdf",
        help="Path to source strategy PDF.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "stage1" / "strategy_spec.json",
        help=(
            "Output path for strategy_spec.json. "
            "The ExtractionResult is written alongside it as extraction_result_*.json "
            "(derived by replacing 'strategy_spec' in the filename)."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-4-6",
        help="Claude model to use for extraction.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K_PER_QUERY,
        help="Chunks selected per section after RRF fusion.",
    )
    parser.add_argument(
        "--no-save-raw",
        action="store_true",
        help="Do not save the raw LLM response.",
    )
    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="Use BM25-only retrieval (ablation baseline, skips dense index).",
    )
    parser.add_argument(
        "--dense-only",
        action="store_true",
        help=(
            f"Use dense-only retrieval (ablation baseline, skips BM25). "
            f"Encoder: {DENSE_MODEL}. Mutually exclusive with --bm25-only."
        ),
    )
    parser.add_argument(
        "--citation",
        type=str,
        default=None,
        help=(
            "Full citation string for the source_paper field. "
            "If provided, the LLM uses it verbatim. "
            "If omitted, the LLM extracts the citation from the document."
        ),
    )
    parser.add_argument(
        "--force-reparse",
        action="store_true",
        help=(
            "Re-run Docling even if a .chunks.json cache exists. "
            "Use after upgrading Docling or changing HybridChunker parameters."
        ),
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help=(
            f"Enable cross-encoder reranking with {RERANKER_MODEL} after RRF fusion. "
            f"RRF fetches {RERANKER_CANDIDATES} candidates per section; the reranker "
            f"selects the final top-k. Ignored when --bm25-only is set."
        ),
    )
    parser.add_argument(
        "--no-nli",
        action="store_true",
        help=(
            "Disable NLI entailment scoring in the v31 attribution report "
            "(lexical verification still runs). Use when the cross-encoder "
            "model cannot be downloaded."
        ),
    )
    parser.add_argument(
        "--no-agentic",
        action="store_true",
        help=(
            "Disable the agentic coverage loop (single-pass extraction only). "
            "By default the loop runs up to --agentic-max-iter times after the "
            "initial extraction, targeting null or low-confidence fields with "
            "focused fallback retrieval and a second LLM call."
        ),
    )
    parser.add_argument(
        "--agentic-max-iter",
        type=int,
        default=3,
        help="Maximum iterations for the agentic coverage loop (default: 3).",
    )
    parser.add_argument(
        "--no-table-notes",
        action="store_true",
        help=(
            "Disable table-note association (ablation). By default, footnote "
            "chunks immediately following a table body are attached to the "
            "table's caption-index entry, so retrieving the table also injects "
            "its notes. Chunk indices and the chunk cache are unaffected "
            "either way; this changes only which chunks accompany a table."
        ),
    )
    parser.add_argument(
        "--no-char-pass",
        action="store_true",
        help=(
            "Disable the per-characteristic definition pass (ablation). By "
            "default, after the agentic loop, each characteristic still "
            "carrying null definition fields (formula, transformation, "
            "lookback, encoding notes, derived_from) receives one focused "
            "extraction call fed its own definition passages. The names come "
            "from the run's own extraction output, not from the prompt."
        ),
    )
    args = parser.parse_args()

    main(
        pdf_path=args.pdf,
        output_path=args.output,
        model=args.model,
        top_k=args.top_k,
        save_raw=not args.no_save_raw,
        bm25_only=args.bm25_only,
        dense_only=args.dense_only,
        citation=args.citation,
        force_reparse=args.force_reparse,
        rerank=args.rerank,
        agentic=not args.no_agentic,
        agentic_max_iter=args.agentic_max_iter,
        use_nli=not args.no_nli,
        table_notes=not args.no_table_notes,
        char_pass=not args.no_char_pass,
    )
