"""
provenance.py — Provenance and evidence attribution: ProvenanceTracker, SupportingEvidence
construction, citation tests (value variants, window statements, lag context),
FieldAssessment derivation, and build_extraction_result.

Extracted from extract.py in the v30 mechanical refactor (no logic changes).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from llm_pipeline.stage1_extraction.schema import (
    AgentTrace,
    ConfidenceLevel,
    ConsistencyIssue,
    EvidenceStatus,
    ExtractionResult,
    FieldAssessment,
    FieldEvidence,
    SourceQuality,
    StrategySpec,
    SupportingEvidence,
)
from llm_pipeline.stage1_extraction.consistency import (
    EvidenceConflictDetector,
)
from llm_pipeline.stage1_extraction.chunking import (
    Chunk,
)


_FIELD_TOKEN_TO_SECTION: dict[str, str] = {
    "oos_start_date":               "evaluation_specification",
    "min_training_periods":         "estimation_specification",
    "scaling_floor":                    "return_construction_specification",
    "weighting":                    "portfolio_construction_specification",
    "data_source":                  "data_specification",
    "date_range_start":             "data_specification",
    "characteristic_lookback_months": "characteristic_specification",
    "lag_months":                   "characteristic_specification",
}


#: Sections whose fields receive evidence records.  The characteristic list is
#: excluded because it is a list of objects, handled separately below.
_EVIDENCE_SECTIONS: tuple[str, ...] = (
    "data_specification",
    "estimation_specification",
    "return_construction_specification",
    "portfolio_construction_specification",
    "evaluation_specification",
)

#: Section fields deliberately given no evidence record, each with its reason.
#:
#: Everything else is tracked.  A field absent from the evidence layer is not
#: merely unreported: it gets no FieldEvidence and no FieldAssessment, so it
#: never reaches the assessment summary, is never verified by attribution,
#: cannot be nulled by enforcement, and cannot appear as a reconstruction
#: blocker.  The entire verification architecture silently does not apply to it,
#: which is why the excluded fields are listed here rather than the included ones.
_EVIDENCE_EXCLUDED: frozenset[str] = frozenset()


def section_evidence_fields(spec) -> dict[str, list[str]]:
    """
    Fields per section that receive an evidence record, derived from the spec.

    Derived rather than listed so a schema addition is tracked automatically.
    test_every_schema_field_has_evidence enforces that nothing falls through.
    """
    out: dict[str, list[str]] = {}
    for section in _EVIDENCE_SECTIONS:
        section_obj = getattr(spec, section, None)
        if section_obj is None:
            continue
        out[section] = [
            name for name in type(section_obj).model_fields
            if name not in _EVIDENCE_EXCLUDED
        ]
    return out


@dataclass
class ProvenanceTracker:
    """
    Records retrieval provenance during Stage 1 extraction.

    Tracks which chunks were in the LLM context window for each schema field
    across both the main extraction pass and every agentic loop iteration.
    Used by build_extraction_result to populate FieldEvidence records.
    """

    # Main pass: section name → list of retrieved Chunks
    section_chunks: dict[str, list["Chunk"]] = field(default_factory=dict)

    # Agentic loop: field token → additional chunks retrieved in targeted passes
    # Accumulates across iterations; deduplicated by chunk.index.
    _field_chunks: dict[str, list["Chunk"]] = field(default_factory=dict)

    # All field tokens ever targeted by the agentic loop.
    # Used by _assess_field to distinguish NOT_STATED from NOT_FOUND.
    targeted_field_tokens: set[str] = field(default_factory=set)

    def record_section_chunks(
        self, section_chunks: dict[str, list["Chunk"]]
    ) -> None:
        """Record the full section → chunk mapping from the main extraction pass."""
        self.section_chunks = {k: list(v) for k, v in section_chunks.items()}

    def record_field_chunks(
        self, field_tokens: list[str], chunks: list["Chunk"]
    ) -> None:
        """
        Record chunks retrieved for specific fields in one agentic loop iteration.
        Each field token receives ALL chunks from that iteration; per-field
        granularity within a pooled retrieval is not available at this stage.
        """
        # Normalise composite tokens so _assess_field can match them via
        # field_path.split(".")[-1].  E.g. "characteristic_lookback_months"
        # is stored as both the full composite and the bare suffix "lookback_months",
        # since characteristic field paths end in the bare suffix.
        normalised: list[str] = []
        for token in field_tokens:
            normalised.append(token)
            if token.startswith("characteristic_"):
                normalised.append(token[len("characteristic_"):])
        self.targeted_field_tokens.update(normalised)
        for token in field_tokens:
            existing = self._field_chunks.get(token, [])
            seen = {c.index for c in existing}
            new_chunks = [c for c in chunks if c.index not in seen]
            self._field_chunks[token] = existing + new_chunks

    def record_evidence_chunks(
        self, field_tokens: list[str], chunks: list["Chunk"]
    ) -> None:
        """
        Record chunks retrieved by the unconditional evidence sweep.

        Unlike record_field_chunks, this does NOT add the tokens to
        targeted_field_tokens: the evidence sweep is not an extraction
        attempt, so it must not flip a null field's epistemic status from
        NOT_STATED to NOT_FOUND.  It only widens the evidence set that
        FieldEvidence records and the EvidenceConflictDetector inspects.
        """
        for token in field_tokens:
            existing = self._field_chunks.get(token, [])
            seen = {c.index for c in existing}
            new_chunks = [c for c in chunks if c.index not in seen]
            self._field_chunks[token] = existing + new_chunks

    def document_coverage(self, total_chunks: int) -> dict:
        """
        Proportion of the document's chunks that entered the model's context at
        least once, across the main pass, the repair iterations, and the
        evidence sweep.

        Distinguishes two failure modes that otherwise look identical:
        a value that was never retrieved (the passage never reached the model)
        from one that was retrieved and misread.  Low coverage indicates the
        retrieval vocabulary is not reaching parts of the document, which is a
        query problem; high coverage with missing values indicates an
        extraction or schema problem.

        Returns counts, the coverage fraction, and the indices never retrieved.
        """
        seen: set[int] = set()
        for chunk_list in self.section_chunks.values():
            seen.update(c.index for c in chunk_list)
        for chunk_list in self._field_chunks.values():
            seen.update(c.index for c in chunk_list)
        never = sorted(set(range(total_chunks)) - seen) if total_chunks else []
        return {
            "chunks_total": total_chunks,
            "chunks_retrieved": len(seen),
            "coverage_fraction": round(len(seen) / total_chunks, 4) if total_chunks else 0.0,
            "chunks_never_retrieved": never,
        }

    def get_chunks_for_field(
        self, field_path: str, section: str
    ) -> list["Chunk"]:
        """
        Return all chunks that were in context for a given field.

        Combines section-level chunks from the main pass with any targeted
        chunks from agentic loop iterations, deduplicated by chunk.index.

        Parameters
        ----------
        field_path : Dot-path like 'data_specification.data_source'.
        section    : Section name like 'data_specification'.
        """
        # Section-level chunks (main extraction pass)
        base = list(self.section_chunks.get(section, []))
        seen = {c.index for c in base}

        # Field-level chunks (agentic loop targeted passes)
        field_token = field_path.split(".")[-1]  # e.g. 'data_source'
        for c in self._field_chunks.get(field_token, []):
            if c.index not in seen:
                base.append(c)
                seen.add(c.index)

        return base

    def get_char_chunks(self) -> list["Chunk"]:
        """
        Return all chunks that were in context for characteristic extraction.

        Combines the characteristic_specification section chunks with any
        chunks targeted by 'characteristic_lookback_months' or 'lag_months'
        agentic passes.
        """
        base = list(self.section_chunks.get("characteristic_specification", []))
        seen = {c.index for c in base}
        for token in ("characteristic_lookback_months", "lag_months"):
            for c in self._field_chunks.get(token, []):
                if c.index not in seen:
                    base.append(c)
                    seen.add(c.index)
        return base


def _chunk_to_supporting_evidence(
    chunk: "Chunk", was_cited: bool
) -> SupportingEvidence:
    """Convert a Chunk to a SupportingEvidence record."""
    return SupportingEvidence(
        chunk_id=chunk.index,
        page=chunk.page,
        section=chunk.section or None,
        element_type=chunk.doc_item_type or chunk.chunk_type or None,
        quote=chunk.text[:200].strip(),
        was_cited=was_cited,
    )


_MONTH_VARIANTS: dict[str, list[str]] = {
    "01": ["january", "jan"],
    "02": ["february", "feb"],
    "03": ["march", "mar"],
    "04": ["april", "apr"],
    "05": ["may"],
    "06": ["june", "jun"],
    "07": ["july", "jul"],
    "08": ["august", "aug"],
    "09": ["september", "sept", "sep"],
    "10": ["october", "oct"],
    "11": ["november", "nov"],
    "12": ["december", "dec"],
}


_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})$")


def _value_match_variants(value: Any) -> list[str]:
    """
    Expand a committed field value into the textual forms a paper might
    plausibly print, all lowercase, for substring matching in chunk text.

    Handles the representational mismatches that defeat literal matching:
      ISO date        '1999-01'       → 'january 1999', 'jan 1999', 'january of 1999', '1999-01'
      snake_case      'credit_excess' → 'credit excess', 'credit_excess'
      numeric + unit  19.0            → '19 bps', '19 bp', '19 basis points', '19.0'
      int             5               → handled by caller context (too short alone)

    Booleans are excluded: True/False never appear verbatim in prose
    ('zero-alpha restriction' ≠ 'False'); matching them is the LLM's job via
    evidence_snippet, not string search.
    """
    if value is None or isinstance(value, bool):
        return []

    variants: list[str] = []
    value_str = str(value).strip()
    lower = value_str.lower()

    # ISO date YYYY-MM → prose month-year forms
    m = _ISO_DATE_RE.match(value_str)
    if m:
        year, month = m.group(1), m.group(2)
        for name in _MONTH_VARIANTS.get(month, []):
            variants.append(f"{name} {year}")
            variants.append(f"{name} of {year}")
            variants.append(f"{name}. {year}")  # abbreviated with period
        variants.append(value_str)
        return variants

    # Numeric → integer form with basis-point unit suffixes
    if isinstance(value, (int, float)):
        as_int = str(int(value)) if float(value) == int(value) else value_str
        variants.extend([
            f"{as_int} bps", f"{as_int} bp", f"{as_int} basis points",
            f"{as_int}bps", f"{as_int}bp",
        ])
        if len(value_str) >= 4:
            variants.append(lower)
        return variants

    # snake_case → spaced form
    if "_" in lower:
        variants.append(lower.replace("_", " "))
        variants.append(lower.replace("_", "-"))
    if len(lower) >= 4:
        variants.append(lower)
    return variants


_NUMBER_WORDS: dict[int, str] = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
}


def _months_value_variants(months: int) -> list[str]:
    """
    Textual forms of an explicit N-month window statement, lowercase.

    v28 policy: a citation for lookback_months / lag_months requires an
    EXPLICIT window statement in the cited text — numeric or word-number
    month forms ('36-month', 'six month', '6 months'), or exact year
    equivalents when the window is a whole number of years ('five-year',
    '5-year').

    Frequency adjectives are deliberately EXCLUDED: 'quarterly' does not
    state a 3-month window and 'annual' does not state a 12-month window —
    they describe measurement frequency, not window length.  Accepting them
    would legitimise type-based inference (the 'annual accounting → 12'
    failure mode).  Values inferred from frequency language therefore remain
    uncited and are correctly reported as INFERENCE.
    """
    variants: list[str] = []
    n = str(months)
    for unit in ("month", "months"):
        variants.extend([f"{n}-{unit}", f"{n} {unit}"])
    word = _NUMBER_WORDS.get(months)
    if word:
        variants.extend([f"{word}-month", f"{word} month", f"{word} months"])
    if months % 12 == 0:
        years = months // 12
        y = str(years)
        for unit in ("year", "years"):
            variants.extend([f"{y}-{unit}", f"{y} {unit}"])
        yw = _NUMBER_WORDS.get(years)
        if yw:
            variants.extend([f"{yw}-year", f"{yw} year", f"{yw} years"])
    return variants


_LAG_CONTEXT_RE = re.compile(r"\blag|\bskip|\bformation")


def _months_was_cited(
    chunk: "Chunk",
    months: Optional[int],
    require_context: bool = False,
) -> bool:
    """
    Citation test for month-window sub-fields (lookback_months, lag_months).

    The parent characteristic's evidence_snippet (typically a table name-row)
    is not reused for the sub-field: reusing it would make any committed value,
    inferred ones included, appear cited ('evidence laundering').  A sub-field
    citation requires the chunk itself to contain an explicit window
    statement matching the value.  See _months_value_variants for the
    accepted forms and the frequency-adjective exclusion policy.

    With require_context=True (used for lag_months) the chunk must ALSO
    contain signal-timing vocabulary (lag/skip/formation).  Rationale: value
    presence alone is context-insensitive citation attribution, and its
    false-positive risk scales with how lexically common the value phrase is.
    'one month' (lag=1, shared by most characteristics) appears in passages
    about unrelated windows — e.g. a beta-estimation description 'daily stock
    returns during one month (t+1)' would cite lag=1 for 26 characteristics.
    Distinctive lookback phrases ('24-month', 'five-year') showed no
    observed false positives, so lookback citations do not require context
    (stopping rule: fix observed failures only).
    """
    # non-positive windows never generate receipts — a '0-month lag'
    # is never stated in prose, so any apparent match is spurious.
    if months is None or months <= 0:
        return False
    chunk_text = chunk.text.lower()
    if not any(_variant_present(chunk_text, v) for v in _months_value_variants(months)):
        return False
    return not (require_context and not _LAG_CONTEXT_RE.search(chunk_text))


def _variant_present(text: str, variant: str) -> bool:
    """
    Boundary-safe variant matching.

    Digit-leading variants must not be preceded by another digit: plain
    substring search lets '0 month' match inside '60 months' and '1 month'
    inside '21 months' (observed: Constant lag=0 cited via 'past 60 months').
    Word-leading variants get a left word boundary for symmetry.
    """
    if variant and variant[0].isdigit():
        return re.search(rf"(?<!\d){re.escape(variant)}", text) is not None
    return re.search(rf"\b{re.escape(variant)}", text) is not None


def _determine_was_cited(
    chunk: "Chunk",
    value: Any,
    evidence_snippet: Optional[str],
) -> bool:
    """
    Heuristic: was this chunk the primary evidence source for a field value?

    Priority 1: evidence_snippet overlap (reliable; LLM-generated for characteristics).
    Priority 2: any normalised variant of the value appears in the chunk.
                       Variants cover representational mismatches between committed
                       values and paper prose: ISO dates vs 'January 1999',
                       snake_case vs spaced, numerics vs '19 bps'.  See
                       _value_match_variants.

    Remaining approximation: booleans and bare small integers (e.g. K=5) still
    cannot be attributed by string matching; explicit LLM-reported chunk
    citations remain future work, gated on measuring this heuristic first.
    """
    chunk_text = chunk.text.lower()

    # Priority 1: evidence_snippet match (first 60 chars to avoid partial-chunk
    # matches on long snippets spanning multiple chunks)
    if (evidence_snippet and len(evidence_snippet) > 15
            and evidence_snippet[:60].lower() in chunk_text):
        return True

    # Priority 2: normalised value-variant match
    return any(variant in chunk_text for variant in _value_match_variants(value))


def _element_type_to_source_quality(element_type: Optional[str]) -> SourceQuality:
    """Map a Docling element type string to a SourceQuality score."""
    if not element_type:
        return SourceQuality.BODY
    et = element_type.lower()
    if "formula" in et or "equation" in et:
        return SourceQuality.EQUATION
    if "table" in et:
        return SourceQuality.TABLE
    if "caption" in et:
        return SourceQuality.CAPTION
    if "footnote" in et:
        return SourceQuality.FOOTNOTE
    return SourceQuality.BODY


def _assess_field(
    field_path: str,
    value: Any,
    fe: FieldEvidence,
    targeted_field_tokens: Optional[set] = None,
) -> FieldAssessment:
    """
    Derive FieldAssessment from a FieldEvidence record.

    Source quality = best SourceQuality among cited chunks (INFERENCE if none).
    Confidence     = HIGH for TABLE/EQUATION; MEDIUM for BODY/CAPTION; LOW otherwise.
    EvidenceStatus:
      FOUND      — value is non-null.
      NOT_FOUND  — value is null AND the agentic loop targeted this field
                   (retrieval ran, but still no evidence was recovered; the
                   paper likely does not state this value).
      NOT_STATED — value is null AND the field was never targeted (agentic loop
                   did not consider this field a gap; paper omits it by design).
    """
    cited = [e for e in fe.retrieved if e.was_cited]

    quality = (
        max(_element_type_to_source_quality(e.element_type) for e in cited)
        if cited
        else SourceQuality.INFERENCE
    )

    if value is not None:
        status = EvidenceStatus.FOUND
    else:
        # Determine whether the loop actively searched for this field
        field_token = field_path.split(".")[-1]
        was_targeted = (
            targeted_field_tokens is not None
            and field_token in targeted_field_tokens
        )
        status = EvidenceStatus.NOT_FOUND if was_targeted else EvidenceStatus.NOT_STATED

    if value is None:
        confidence = ConfidenceLevel.LOW
    elif quality in (SourceQuality.EQUATION, SourceQuality.TABLE):
        confidence = ConfidenceLevel.HIGH
    elif quality in (SourceQuality.BODY, SourceQuality.CAPTION):
        confidence = ConfidenceLevel.MEDIUM
    else:
        confidence = ConfidenceLevel.LOW

    return FieldAssessment(
        field_path=field_path,
        source_quality=quality,
        confidence=confidence,
        evidence_status=status,
        evidence_complete=fe.evidence_complete,
    )


def build_extraction_result(
    spec: StrategySpec,
    tracker: ProvenanceTracker,
    pipeline_version: str = "v30",
    agent_trace: Optional[AgentTrace] = None,
    consistency_issues: Optional[list[ConsistencyIssue]] = None,
) -> ExtractionResult:
    """
    Assemble the ExtractionResult from a finalised StrategySpec and the
    ProvenanceTracker populated during extraction.

    Iterates over every scalar field in the six schema sections and every
    characteristic in the characteristic_specification, building a
    FieldEvidence record (raw provenance) and a FieldAssessment record
    (derived quality) for each.

    Parameters
    ----------
    spec             : Finalised StrategySpec after all agentic loop iterations.
    tracker          : ProvenanceTracker populated during extraction.
    pipeline_version : Version tag written into the ExtractionResult.
    agent_trace      : Structured agentic loop record from run_agentic_loop.
                       If provided, embedded in ExtractionResult and used to
                       assign EvidenceStatus.NOT_FOUND to fields the loop
                       targeted but could not recover.

    Returns
    -------
    ExtractionResult with field_evidence, field_assessment, and agent_trace.
    """
    field_evidence: dict[str, FieldEvidence] = {}
    field_assessment: dict[str, FieldAssessment] = {}
    targeted_tokens = tracker.targeted_field_tokens  # set of field tokens the loop searched

    # ------------------------------------------------------------------
    # Section scalar fields
    # ------------------------------------------------------------------
    for section, field_names in section_evidence_fields(spec).items():
        section_obj = getattr(spec, section)
        for fname in field_names:
            field_path = f"{section}.{fname}"
            value = getattr(section_obj, fname, None)

            chunks = tracker.get_chunks_for_field(field_path, section)
            supporting = [
                _chunk_to_supporting_evidence(c, _determine_was_cited(c, value, None))
                for c in chunks
            ]
            cited = [e for e in supporting if e.was_cited]
            evidence_complete = value is not None and len(cited) > 0

            fe = FieldEvidence(
                field_path=field_path,
                retrieved=supporting,
                evidence_complete=evidence_complete,
            )
            field_evidence[field_path] = fe
            field_assessment[field_path] = _assess_field(
                field_path, value, fe, targeted_tokens
            )

    # ------------------------------------------------------------------
    # Characteristics
    # ------------------------------------------------------------------
    char_chunks = tracker.get_char_chunks()

    for char in spec.characteristic_specification.characteristics:
        snippet = char.evidence_snippet or ""

        # Whole-characteristic evidence (presence in paper)
        char_path = f"characteristic[{char.name}]"
        char_supporting = [
            _chunk_to_supporting_evidence(
                c, _determine_was_cited(c, char.name, snippet)
            )
            for c in char_chunks
        ]
        char_cited = [e for e in char_supporting if e.was_cited]
        char_fe = FieldEvidence(
            field_path=char_path,
            retrieved=char_supporting,
            evidence_complete=len(char_cited) > 0,
        )
        field_evidence[char_path] = char_fe
        field_assessment[char_path] = _assess_field(
            char_path, char.name, char_fe, targeted_tokens
        )

        # lookback_months sub-field
        # citation requires an explicit window statement in the chunk
        # itself (e.g. '24-month', 'five-year').  The parent characteristic's
        # snippet is NOT inherited — that path laundered inferred values into
        # apparently-cited ones (see _months_was_cited).
        lb_path = f"characteristic[{char.name}].lookback_months"
        lb_supporting = [
            _chunk_to_supporting_evidence(
                c, _months_was_cited(c, char.lookback_months)
            )
            for c in char_chunks
        ]
        lb_cited = [e for e in lb_supporting if e.was_cited]
        lb_fe = FieldEvidence(
            field_path=lb_path,
            retrieved=lb_supporting,
            evidence_complete=(char.lookback_months is not None and len(lb_cited) > 0),
        )
        field_evidence[lb_path] = lb_fe
        field_assessment[lb_path] = _assess_field(
            lb_path, char.lookback_months, lb_fe, targeted_tokens
        )

        # lag_months sub-field (explicit window statement required; the
        # chunk must also contain signal-timing vocabulary, because the
        # lag=1 phrase 'one month' is too common for value-presence alone)
        lag_path = f"characteristic[{char.name}].lag_months"
        lag_supporting = [
            _chunk_to_supporting_evidence(
                c, _months_was_cited(c, char.lag_months, require_context=True)
            )
            for c in char_chunks
        ]
        lag_cited = [e for e in lag_supporting if e.was_cited]
        lag_fe = FieldEvidence(
            field_path=lag_path,
            retrieved=lag_supporting,
            evidence_complete=(char.lag_months is not None and len(lag_cited) > 0),
        )
        field_evidence[lag_path] = lag_fe
        field_assessment[lag_path] = _assess_field(
            lag_path, char.lag_months, lag_fe, targeted_tokens
        )

    # Detect retrieval conflicts in scalar metadata fields.
    evidence_conflicts = EvidenceConflictDetector().detect(field_evidence, spec)

    return ExtractionResult(
        strategy=spec,
        field_evidence=field_evidence,
        field_assessment=field_assessment,
        agent_trace=agent_trace,
        consistency_issues=consistency_issues or [],
        evidence_conflicts=evidence_conflicts,
        pipeline_version=pipeline_version,
        extraction_timestamp=datetime.now(timezone.utc).isoformat(),
    )
