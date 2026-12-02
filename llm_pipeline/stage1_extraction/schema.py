"""
Intermediate Representation (IR) schema for Stage 1 extraction.

Defines six Pydantic sections that together capture a complete quantitative
strategy specification as extracted from a source PDF. The schema is
strategy-agnostic: field names and characteristic lists are populated by
the LLM from the document; no paper-specific values are hardcoded here.

Schema sections:
    1. DataSpecification
    2. CharacteristicSpecification  (contains list[CharacteristicDef])
    3. EstimationSpecification
    4. ReturnConstructionSpecification
    5. PortfolioConstructionSpecification
    6. EvaluationSpecification

The root model StrategySpec assembles all six sections and can be
serialised to / deserialised from JSON:

    spec = StrategySpec.model_validate(data)
    spec.model_dump_json(indent=2)
"""

from __future__ import annotations

from enum import Enum, IntEnum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Document metadata
# ---------------------------------------------------------------------------

class DocumentMetadata(BaseModel):
    """
    Structured bibliographic metadata extracted from the source document.

    Kept separate from source_paper (a free-text citation string) so that
    Stage 2 can use title/authors programmatically (e.g. for code comments)
    without parsing a free-text string.
    """

    title: Optional[str] = Field(
        default=None,
        description="Paper title verbatim as it appears on the document cover or header.",
    )
    authors: list[str] = Field(
        default_factory=list,
        description="Author names in order of appearance (Last, First or as written).",
    )
    year: Optional[int] = Field(
        default=None,
        description="Publication year as an integer.",
    )
    doi: Optional[str] = Field(
        default=None,
        description="DOI string if present in the document (without 'doi:' prefix).",
    )


class ConfidenceLevel(str, Enum):
    """
    Per-field extraction confidence rating.

    Set by the LLM during SCoT extraction based on the quality of evidence
    in the retrieved passages. Used in the evaluation chapter to audit
    extraction fidelity without re-running the pipeline.

    HIGH   : Value is explicitly stated verbatim in the retrieved text
             (e.g. listed in a table, quoted as a numerical constant).
    MEDIUM : Value is inferred from prose description or context
             (e.g. "the model uses five factors" → n_factors_K=5).
    LOW    : Value is assumed from domain knowledge or absent from the
             retrieved passages; may require manual verification.
    """

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class MetricType(str, Enum):
    """
    Class of an evaluation metric reported by the paper.

    Distinguishes what a metric measures, which determines what Stage 2 must
    compute it from.  The vocabulary is general to empirical asset pricing,
    not specific to any model family.

    prediction_accuracy : accuracy of forecast returns against realisations
                          (R-squared, RMSE, MAE, MSPE). Requires predicted and
                          realised return series.
    portfolio_performance : performance of the traded strategy (Sharpe ratio,
                          information ratio, Sortino ratio, maximum drawdown).
                          Requires a portfolio return series.
    pricing             : ability of the model to explain the cross-section
                          (alpha, pricing errors, relative pricing error).
                          Requires factor or benchmark regressions.
    signal_quality      : informativeness of the raw signal before portfolio
                          construction (information coefficient, rank IC, hit
                          rate). Requires signal and forward-return series.
    """

    PREDICTION_ACCURACY = "prediction_accuracy"
    PORTFOLIO_PERFORMANCE = "portfolio_performance"
    PRICING = "pricing"
    SIGNAL_QUALITY = "signal_quality"


class StrategyFamily(str, Enum):
    """
    Structured dispatch key for the estimation technique.

    Companion to the free-text `model_type`, following the same pattern as
    `scale` / `scale_type`: the paper's own label is preserved verbatim while
    this closed vocabulary drives Stage 2 code generation, since each family
    produces structurally different backtest code.

    latent_factor             : returns modelled via latent/statistical factors
                                whose loadings depend on characteristics
                                (e.g. instrumented or conditional factor models).
    characteristic_regression : returns regressed directly on characteristics
                                cross-sectionally (e.g. two-pass procedures).
    cross_sectional_sort      : assets ranked on a signal and grouped into
                                quantile portfolios; no fitted return model.
    machine_learning          : returns predicted by a learned non-linear model
                                over a characteristic feature set.
    portfolio_optimisation    : weights obtained from an explicit optimisation
                                (mean-variance, risk budgeting, or similar).
    """

    LATENT_FACTOR = "latent_factor"
    CHARACTERISTIC_REGRESSION = "characteristic_regression"
    CROSS_SECTIONAL_SORT = "cross_sectional_sort"
    MACHINE_LEARNING = "machine_learning"
    PORTFOLIO_OPTIMISATION = "portfolio_optimisation"


class ScaleType(str, Enum):
    """
    Structured cross-sectional standardisation type.

    Used by Stage 2 for code dispatch; the companion free-text `scale` field
    on CharacteristicDef carries the formula detail when this is 'other'.

    rank_normalized_half : rank / (N+1) - 0.5  →  maps to [-0.5, 0.5].
                           Common convention in characteristic-based factor
                           papers.
    z_score              : (x - mean) / std, cross-sectionally each period.
    none                 : no standardisation (e.g. the constant instrument).
    other                : any other scheme; described in the `scale` field.
    """

    rank_normalized_half = "rank_normalized_half"
    z_score = "z_score"
    none = "none"
    other = "other"


class ExtractionPolicy(str, Enum):
    """
    Epistemic contract for a schema field: describes *how* the value should
    be obtained from the source document, not what the value represents.

    This annotation is domain-agnostic — the same categories apply to any
    empirical paper regardless of subject matter (finance, medicine, NLP, etc.)
    and are therefore transferable to any future paper the pipeline processes.

    EXPLICIT   : The value must appear verbatim or near-verbatim in the
                 source document.  The extractor should return null if no
                 direct statement is found; derivation by arithmetic or
                 inference is not permitted.  Examples: transaction_cost_bps,
                 data_source, date_range_start, scaling_floor.

    DERIVABLE  : The value may be computed from other values that are
                 themselves explicitly stated.  The derivation must be
                 deterministic (e.g. sample_length = end_date - start_date)
                 and grounded in explicit evidence, not assumed from domain
                 knowledge.  Currently no schema fields are classified here;
                 reserved for future additions such as sample_length_months.

    SELECTION  : Multiple plausible candidate values exist in the document
                 (each explicitly stated), and the correct value is the one
                 matching the field's semantic definition rather than the most
                 prominent or most recently mentioned candidate.  The field
                 description must specify the selection criterion precisely so
                 the extractor can resolve the ambiguity deterministically.
                 Example: oos_start_date, where both the estimation burn-in
                 end and the comparison-table evaluation window are present.

    Implementation stages
    ---------------------
    Stage A (current): annotation only.  Policies are recorded here and cited
        in the dissertation to explain extraction semantics and justify design
        decisions.  No runtime enforcement.

    Stage B (planned): policy drives prompt template selection.  The focused
        re-extraction prompt will be generated from the field's policy rather
        than from per-field prose descriptions, eliminating duplication across
        SCoT and focused-extraction prompts.

    Stage C (planned, gated): validator enforces policy post-extraction.
        A FOUND value on an EXPLICIT field with no cited evidence triggers a
        NOT_FOUND reclassification.  NOT version-scheduled: activation is
        conditional on the citation-linking heuristic (_determine_was_cited)
        being empirically validated first.  Enforcing policy on an unreliable
        citation signal would mass-reclassify correctly extracted fields whose
        citations fail only due to representational mismatch (e.g. K=5,
        intercept=False).  Diagnostic metrics should not become decision
        criteria until their own reliability has been validated.

    Only fields with documented extraction failures in v20–v23 are annotated
    initially.  The registry is extensible to additional fields without
    architectural modification.
    """

    EXPLICIT   = "EXPLICIT"
    DERIVABLE  = "DERIVABLE"
    SELECTION  = "SELECTION"


# ---------------------------------------------------------------------------
# Semantic consistency types
# ---------------------------------------------------------------------------

class Severity(str, Enum):
    """
    Severity of a detected semantic consistency issue.

    ERROR   : The inconsistency makes the StrategySpec logically impossible
              to execute correctly (e.g. evaluation window before burn-in ends,
              portfolio fractions summing to > 1).  Stage 2 should not proceed
              without resolution.
    WARNING : A likely extraction error that may produce incorrect backtest
              results but does not make the spec unexecutable (e.g. all
              momentum lags equal to 1 when a skip-month convention is expected).
    INFO    : An observation that warrants human inspection but may be
              intentional (e.g. transaction cost set to 0).
    """

    ERROR   = "ERROR"
    WARNING = "WARNING"
    INFO    = "INFO"


class ConsistencyCode(str, Enum):
    """
    Machine-readable code for each consistency rule violation.

    Codes are stable identifiers for the repair loop to branch on.  Human-
    readable descriptions are carried in ConsistencyIssue.description.

    K_CONFLICT                   : Factor count K is missing or contradicts
                                   model type requirements.
    LAG_INCONSISTENCY            : Characteristic lag values are inconsistent
                                   with the paper's signal-construction convention
                                   (e.g. momentum signals without a skip month).
    TRAINING_WINDOW_MISMATCH     : OOS evaluation window starts before the
                                   minimum training burn-in period is complete.
    TRANSACTION_COST_INCONSISTENT: Transaction cost fields are internally
                                   contradictory (e.g. cost stated but marked
                                   as not applied).
    PORTFOLIO_RULE_INVALID       : Portfolio construction parameters are
                                   logically invalid (e.g. long + short
                                   fractions exceed 1.0).
    TEMPORAL_INFEASIBLE          : The stated sample cannot accommodate the
                                   history the strategy requires (e.g. a
                                   characteristic lookback longer than the
                                   sample itself).
    LONG_SHORT_CONTRADICTION     : The specification declares a long-only
                                   construction while also carrying a short
                                   leg, or the reverse.
    SCALING_INCOHERENT           : Return-scaling parameters are mutually
                                   incoherent (e.g. a scaling floor stated
                                   with no scaling method to apply it to).
    HORIZON_MISMATCH             : Two horizon-valued fields are mutually
                                   implausible (e.g. rebalancing more often
                                   than the signal can change).
    """

    K_CONFLICT                    = "K_CONFLICT"
    LAG_INCONSISTENCY             = "LAG_INCONSISTENCY"
    TRAINING_WINDOW_MISMATCH      = "TRAINING_WINDOW_MISMATCH"
    TRANSACTION_COST_INCONSISTENT = "TRANSACTION_COST_INCONSISTENT"
    PORTFOLIO_RULE_INVALID        = "PORTFOLIO_RULE_INVALID"
    TEMPORAL_INFEASIBLE           = "TEMPORAL_INFEASIBLE"
    LONG_SHORT_CONTRADICTION      = "LONG_SHORT_CONTRADICTION"
    SCALING_INCOHERENT            = "SCALING_INCOHERENT"
    HORIZON_MISMATCH              = "HORIZON_MISMATCH"


class ConsistencyIssue(BaseModel):
    """
    One semantic consistency violation detected by the ConsistencyChecker.

    Produced by ConsistencyRule.check; collected by ConsistencyChecker.run.
    Stored in ExtractionResult.consistency_issues and emitted to
    consistency_issues_vN.csv for dissertation analysis.

    The ``fields`` list names every schema field implicated in the violation.
    collect_repair_targets in consistency.py unions these lists to produce
    the repair token set fed to the agentic loop alongside check_coverage
    targets.
    """

    code: ConsistencyCode = Field(
        description="Machine-readable rule violation code."
    )
    severity: Severity = Field(
        description="Impact level of the inconsistency."
    )
    fields: list[str] = Field(
        description=(
            "Field paths implicated in this inconsistency, "
            "e.g. ['evaluation_specification.oos_start_date', "
            "'estimation_specification.min_training_periods']."
        )
    )
    description: str = Field(
        description="Human-readable explanation of the inconsistency detected."
    )


# ---------------------------------------------------------------------------
# Field metadata (Stage A)
# ---------------------------------------------------------------------------

class FieldMetadata:
    """
    Behavioural metadata for a schema field, keyed by field path in FIELD_METADATA.

    Currently contains only extraction_policy; designed to grow without a
    structural refactor when additional annotations are needed (e.g. required,
    repairable, confidence_threshold, is_composite).

    Deliberately a plain class rather than a Pydantic model: FieldMetadata is
    pipeline configuration, not strategy data, and must never appear in the
    StrategySpec JSON consumed by Stage 2.

    Stage A (current): annotation only — used in dissertation and available
        to future prompt generation (Stage B) and policy validation (Stage C).
    """

    __slots__ = ("extraction_policy",)

    def __init__(self, extraction_policy: ExtractionPolicy) -> None:
        self.extraction_policy = extraction_policy

    def __repr__(self) -> str:
        return f"FieldMetadata(extraction_policy={self.extraction_policy!r})"


def _fm(policy: ExtractionPolicy) -> FieldMetadata:
    """Shorthand constructor for FIELD_METADATA entries."""
    return FieldMetadata(extraction_policy=policy)


FIELD_METADATA: dict[str, FieldMetadata] = {
    # data_specification
    # ------------------
    # Both dates must be read verbatim from the paper's data description.
    # Do NOT infer by arithmetic (end_date - sample_length) or from footnotes
    # describing a different sub-sample.
    "data_specification.data_source":      _fm(ExtractionPolicy.EXPLICIT),
    "data_specification.date_range_start": _fm(ExtractionPolicy.EXPLICIT),
    "data_specification.date_range_end":   _fm(ExtractionPolicy.EXPLICIT),

    # estimation_specification
    # ------------------------
    # min_training_periods is stated in the paper as a burn-in or initial
    # window requirement; it must not be conflated with the OOS evaluation
    # window start date, which is a separate concept (see oos_start_date).
    "estimation_specification.min_training_periods": _fm(ExtractionPolicy.EXPLICIT),

    # return_construction_specification
    # ----------------------------------
    "return_construction_specification.scaling_floor": _fm(ExtractionPolicy.EXPLICIT),

    # portfolio_construction_specification
    # ------------------------------------
    "portfolio_construction_specification.weighting": _fm(ExtractionPolicy.EXPLICIT),

    # evaluation_specification
    # ------------------------
    # oos_start_date is SELECTION because two candidate dates typically coexist:
    # (a) the first possible OOS prediction date (sample_start + min_training_periods,
    #     sometimes derivable from burn-in language) and (b) the explicitly reported
    #     evaluation window start in the paper's performance tables.
    # The schema requests (b). Annotation as SELECTION captures the ambiguity and
    # justifies the precise field description that resolves it.
    "evaluation_specification.oos_start_date":       _fm(ExtractionPolicy.SELECTION),
    "evaluation_specification.transaction_cost_bps": _fm(ExtractionPolicy.EXPLICIT),

    # characteristic_specification (sub-fields)
    # ------------------------------------------
    # lookback_months must be explicitly stated per characteristic; if absent,
    # the field is null (NOT_STATED).  No cross-characteristic defaults are applied.
    "characteristic_specification.lookback_months":  _fm(ExtractionPolicy.EXPLICIT),
    # lag_months deferred: in some papers the lag is convention-derived
    # (e.g. "we follow Jegadeesh-Titman") rather than explicitly stated,
    # making EXPLICIT too strict before a second paper has been tested.
}


# ---------------------------------------------------------------------------
# Provenance and assessment types
# ---------------------------------------------------------------------------

class SourceQuality(IntEnum):
    """
    Source quality score for FieldAssessment, derived from the Docling element
    type of the best cited evidence chunk. Higher is better.

    Used in the post-extraction FieldAssessment pass.  Confidence is derived by
    the pipeline, not reported by the LLM.

    EQUATION = 5 : value stated in a mathematical equation (most reliable)
    TABLE    = 4 : value listed in a structured table
    CAPTION  = 3 : value in a table/figure caption
    BODY     = 2 : value in body prose (standard text)
    FOOTNOTE = 1 : value in a footnote (lower salience)
    INFERENCE = 0: no retrieved chunk supports it; value was inferred
    """

    EQUATION  = 5
    TABLE     = 4
    CAPTION   = 3
    BODY      = 2
    FOOTNOTE  = 1
    INFERENCE = 0


class EvidenceStatus(str, Enum):
    """
    Epistemic status of a field's extracted value.

    FOUND      : Value is non-null and supported by at least one retrieved chunk.
    NOT_STATED : Value is null; the paper does not appear to state it explicitly
                 (e.g. a parameter that is not applicable to this model, or a
                 definition deferred entirely to a cited paper).
    NOT_FOUND  : Value is null; the pipeline believes the paper should state it
                 but retrieval was unable to recover it.  Used by the
                 evidence-based coverage to distinguish hard omissions from
                 retrieval failures.
    CONFLICT   : Multiple retrieved passages provide distinct explicit values
                 for a single-valued field.  The extracted value reflects the
                 highest-ranked passage; the conflict is logged for inspection.
    """

    FOUND      = "FOUND"
    NOT_STATED = "NOT_STATED"
    NOT_FOUND  = "NOT_FOUND"
    CONFLICT   = "CONFLICT"


class SupportingEvidence(BaseModel):
    """
    A single retrieved chunk that was in the LLM context window when a field
    was extracted.  One FieldEvidence record holds a list of these.

    Raw provenance: captured at extraction time, never derived post-hoc.
    FieldAssessment uses this list to compute source quality and confidence.
    Stage 2 never receives SupportingEvidence — it receives only StrategySpec.
    """

    chunk_id: int = Field(
        description="Position of this chunk in the document chunk list (0-indexed)."
    )
    page: Optional[int] = Field(
        default=None,
        description="Page number from Docling metadata (1-indexed).",
    )
    section: Optional[str] = Field(
        default=None,
        description="Nearest section heading above this chunk, from Docling.",
    )
    element_type: Optional[str] = Field(
        default=None,
        description=(
            "Docling DocItemLabel for this chunk: TEXT, TABLE, FORMULA, "
            "FOOTNOTE, CAPTION, LIST_ITEM, etc.  Drives SourceQuality scoring."
        ),
    )
    quote: str = Field(
        description="Verbatim excerpt from the chunk text, truncated to ≤ 200 chars."
    )
    was_cited: bool = Field(
        default=False,
        description=(
            "True if the LLM used this chunk as primary evidence when extracting "
            "the field value (inferred via evidence_snippet text matching). "
            "False means the chunk was retrieved into context but not directly cited."
        ),
    )


class FieldEvidence(BaseModel):
    """
    Provenance record for one schema field: all chunks that were in the LLM
    context window when that field was extracted.

    Populated during extraction; assessed post-hoc in build_extraction_result.
    Stage 2 never receives FieldEvidence.
    """

    field_path: str = Field(
        description=(
            "Dot-path identifying the field, e.g. 'data_specification.data_source' "
            "or 'characteristic[Bond age].lookback_months'."
        )
    )
    retrieved: list[SupportingEvidence] = Field(
        default_factory=list,
        description="All chunks retrieved for this field (both cited and uncited).",
    )
    evidence_complete: bool = Field(
        default=False,
        description=(
            "True if the field has a non-null value AND at least one cited chunk. "
            "False for inferred values or when no supporting evidence exists."
        ),
    )


class FieldAssessment(BaseModel):
    """
    Derived quality assessment for one schema field, computed post-extraction
    from FieldEvidence.  Never set inline during LLM extraction.

    In v23 the confidence score is a pipeline heuristic derived from the
    source quality of the best cited chunk.  v26 will replace this with a
    proper calibrated rule-based classifier using all available pipeline signals.
    """

    field_path: str = Field(description="Dot-path of the assessed field.")
    source_quality: SourceQuality = Field(
        default=SourceQuality.INFERENCE,
        description=(
            "Best SourceQuality among cited evidence chunks. "
            "INFERENCE if no chunk was cited."
        ),
    )
    confidence: ConfidenceLevel = Field(
        default=ConfidenceLevel.LOW,
        description=(
            "Pipeline-derived confidence: HIGH for TABLE/EQUATION evidence, "
            "MEDIUM for BODY/CAPTION, LOW for FOOTNOTE/INFERENCE or null values."
        ),
    )
    evidence_status: EvidenceStatus = Field(
        default=EvidenceStatus.NOT_STATED,
        description="Whether the paper explicitly states this field's value.",
    )
    evidence_complete: bool = Field(
        default=False,
        description="Mirrors FieldEvidence.evidence_complete.",
    )


class RepairIteration(BaseModel):
    """
    Structured record of one agentic loop iteration.

    Captures which fields were targeted, how many chunks were retrieved,
    and what values changed as a result of the focused re-extraction call.
    Used to populate AgentTrace in ExtractionResult and to generate the
    agentic loop section in run_metadata.
    """

    iteration: int = Field(description="1-indexed iteration number.")
    fields_targeted: list[str] = Field(
        description="Field tokens passed to the focused re-extraction call."
    )
    chunks_retrieved: int = Field(
        description="Total chunks in the targeted retrieval pool for this iteration."
    )
    changes: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "List of {field, old, new} dicts describing every value updated "
            "by the merge step. Empty if no values changed."
        ),
    )


class AgentTrace(BaseModel):
    """
    Complete agentic loop trace for one extraction run.

    Aggregates all RepairIteration records and provides summary statistics
     (repair rate, convergence speed, token cost).
    """

    total_iterations: int = Field(
        default=0,
        description="Number of agentic loop iterations that actually executed.",
    )
    total_fields_repaired: int = Field(
        default=0,
        description="Total number of field values recovered across all iterations.",
    )
    repair_iterations: list[RepairIteration] = Field(
        default_factory=list,
        description="Per-iteration repair records in execution order.",
    )
    unresolved_targets: list[str] = Field(
        default_factory=list,
        description=(
            "Field tokens targeted by the repair loop in two or more "
            "iterations that never produced a value (v36+). Derived from the "
            "trace rather than self-reported, so it cannot be omitted by the "
            "model. Repeated targeting without resolution means either the "
            "paper does not state the value, or the schema has no field able "
            "to hold what the paper does state. Cross-reference the "
            "'UNMAPPED:' entries in extraction_notes to distinguish the two: "
            "an unresolved target with a matching UNMAPPED note indicates a "
            "schema gap rather than an extraction failure."
        ),
    )


class EvidenceConflict(BaseModel):
    """
    Diagnostic record produced by EvidenceConflictDetector.

    Created when multiple retrieved passages for a scalar metadata field
    contain distinct explicit values.  The extracted spec value reflects the
    highest-ranked passage; this record surfaces the conflict for inspection.

    This is the third epistemic state alongside FieldEvidence (FOUND /
    NOT_STATED / NOT_FOUND): CONFLICT signals that the retrieval pipeline
    found multiple explicit values and could not determine which is correct
    from ranking alone.  The EvidenceStatus.CONFLICT enum value is set on
    the corresponding FieldAssessment when a conflict is detected.
    """

    field_path: str = Field(description="Dot-path of the conflicting field.")
    extracted_value: Any = Field(
        description="The value committed to the StrategySpec (from highest-ranked passage)."
    )
    candidate_values: list[str] = Field(
        description="Distinct normalised values found across retrieved passages."
    )
    chunk_indices: list[int] = Field(
        description="Indices of the chunks that contributed conflicting values."
    )
    description: str = Field(
        description="Human-readable summary of the conflict for diagnostic output."
    )


class CitationRecord(BaseModel):
    """
    Per-field semantic attribution record.

    Produced by the attribution layer from the citations object the LLM
    reports at extraction time (chunk-ID reporting: the model names which
    retrieved chunk supported each committed value; the StrategySpec itself
    carries no citation fields, keeping the IR pristine).

    Verification is two-track: a deterministic sentence-scoped lexical check
    (one sentence must contain both the field's anchor and the value
    statement) and NLI entailment scoring (a cross-encoder scores the
    templated claim against the cited chunk text as sole premise).  Where the
    two tracks agree, the verdict is treated as settled; disagreements form
    the human calibration set.

    REPORT-ONLY: `would_enforce` records what enforcement WOULD do
    (null an EXPLICIT-policy field whose citation fails verification) without
    doing it.  Enforcement activation is gated on calibration.
    """

    field_path: str = Field(description="Dot-path of the attributed field.")
    value: Any = Field(description="The committed value being attributed.")
    reported_chunk_ids: list[int] = Field(
        default_factory=list,
        description="Chunk indexes the LLM reported as sources for this value.",
    )
    claim: Optional[str] = Field(
        default=None,
        description="Templated natural-language claim tested against the cited text.",
    )
    lexical_supported: Optional[bool] = Field(
        default=None,
        description=(
            "Sentence-scoped lexical verdict: True if one sentence of the cited "
            "text contains both the field anchor and the value statement. None "
            "if no template applies to this field."
        ),
    )
    nli_entailment: Optional[float] = Field(
        default=None,
        description=(
            "NLI entailment probability of the claim given the cited chunk text "
            "as premise. None if the NLI model was unavailable for this run."
        ),
    )
    verdict: str = Field(
        default="UNSCORED",
        description=(
            "SUPPORTED (tracks agree positive), UNSUPPORTED (tracks agree "
            "negative), DISAGREE (tracks differ; calibration item), UNSCORED "
            "(no citation reported or no template applies)."
        ),
    )
    global_supported: Optional[bool] = Field(
        default=None,
        description=(
            "Result of the sentence-scoped audit over the FULL chunk corpus "
            "(v31 calibrated policy). Distinguishes miscitation (cited chunk "
            "fails but support exists elsewhere: True) from fabrication (no "
            "support anywhere: False). None when no template applies or the "
            "check was not needed."
        ),
    )
    would_enforce: bool = Field(
        default=False,
        description=(
            "True if enforcement would null this field. Calibrated two-condition "
            "rule (v31c+): EXPLICIT policy AND cited-chunk verification failed "
            "or absent AND global audit finds no support anywhere in the "
            "document. Whether enforcement is applied is recorded in "
            "enforcement_applied."
        ),
    )
    enforcement_applied: bool = Field(
        default=False,
        description=(
            "True if enforcement actually reset this field to null in the "
            "enforced specification. Always False in report-only runs."
        ),
    )


class ExtractionResult(BaseModel):
    """
    Full output of Stage 1: the clean StrategySpec plus per-field provenance,
    quality assessment, and agentic loop trace.

    Stage 2 receives only ``strategy`` (the StrategySpec).  The evidence,
    assessment, and trace dicts are consumed by the evaluation framework
    (Chapter 5) and by the semantic consistency checker.

    Epistemic states:
      FOUND      — a single explicit value was retrieved and extracted.
      NOT_STATED — no explicit value was found; the field is legitimately absent.
      NOT_FOUND  — the loop searched but could not recover the value.
      CONFLICT   — multiple distinct explicit values were retrieved; the highest-
                   ranked passage value was committed but the conflict is logged
                   in evidence_conflicts for inspection.
    """

    strategy: StrategySpec = Field(
        description="Clean strategy specification; the sole input to Stage 2."
    )
    field_evidence: dict[str, FieldEvidence] = Field(
        default_factory=dict,
        description="Provenance records keyed by field_path.",
    )
    field_assessment: dict[str, FieldAssessment] = Field(
        default_factory=dict,
        description="Quality assessments keyed by field_path.",
    )
    agent_trace: Optional[AgentTrace] = Field(
        default=None,
        description=(
            "Structured record of the agentic coverage loop: iterations run, "
            "fields targeted per iteration, and values repaired. "
            "None if the agentic loop was disabled (--no-agentic)."
        ),
    )
    consistency_issues: list[ConsistencyIssue] = Field(
        default_factory=list,
        description=(
            "Semantic consistency issues detected by ConsistencyChecker after "
            "the final agentic repair iteration. Empty list means no issues "
            "were detected. Populated only in v25+."
        ),
    )
    evidence_conflicts: list[EvidenceConflict] = Field(
        default_factory=list,
        description=(
            "Retrieval conflicts detected by EvidenceConflictDetector (v26+). "
            "Each entry records a scalar metadata field where multiple distinct "
            "explicit values were found across retrieved passages.  Empty list "
            "means no conflicts were detected."
        ),
    )
    citation_report: list["CitationRecord"] = Field(
        default_factory=list,
        description=(
            "Semantic attribution report (v31+). One record per field for which "
            "the LLM reported a source chunk at extraction time. REPORT-ONLY in "
            "v31: entailment verdicts are recorded but never modify committed "
            "values; enforcement is gated on calibration against a "
            "human-adjudicated sample."
        ),
    )
    pipeline_version: str = Field(
        default="v32",
        description="Pipeline version tag for this extraction run.",
    )
    extraction_timestamp: Optional[str] = Field(
        default=None,
        description="ISO-8601 UTC timestamp when this result was produced.",
    )


# ---------------------------------------------------------------------------
# Leaf types
# ---------------------------------------------------------------------------

class CharacteristicDef(BaseModel):
    """
    One characteristic (predictive signal) in the strategy specification.

    Fields are deliberately generic so the same model applies to any
    characteristic-based corporate bond strategy, regardless of the
    estimation technique (factor model, cross-sectional regression, or
    portfolio sort).
    """

    name: str = Field(
        description="Characteristic name as stated in the paper (verbatim)."
    )
    representation: str = Field(
        description=(
            "Variable type: 'continuous', 'ordinal', 'binary', or 'constant'. "
            "Drives how the characteristic is encoded as a predictive signal. "
            "'constant' denotes a degenerate column that takes the same value "
            "for every asset in every period (an intercept term); it is "
            "neither an indicator nor a measured quantity, and it receives no "
            "cross-sectional standardisation."
        )
    )
    description: Optional[str] = Field(
        default=None,
        description=(
            "The paper's plain-language defining sentence for this "
            "characteristic, verbatim or near-verbatim (v38+), e.g. a "
            "statement of what the quantity measures and in what units. "
            "Distinct from `formula` (the mathematical definition) and from "
            "`encoding_notes` (encoding detail and extraction provenance). "
            "Null if the paper provides no defining sentence."
        ),
    )
    encoding_notes: Optional[str] = Field(
        default=None,
        description=(
            "Free-text encoding detail when representation alone is "
            "insufficient, e.g. 'ordinal 1-22 per S&P rating scale'."
        ),
    )
    derived_from: Optional[list[str]] = Field(
        default=None,
        description=(
            "Component characteristics this one is constructed from, when it is "
            "not a primitive signal (v36+). Populated for interactions (a product "
            "or cross of two characteristics) and for transformations of another "
            "listed characteristic. Names must match other entries in the "
            "characteristics list where those components are themselves listed. "
            "Null for primitive characteristics measured directly from data. "
            "Stage 2 requires this to construct the derived series rather than "
            "treating it as an independent data field."
        ),
    )
    transformation: Optional[str] = Field(
        default=None,
        description=(
            "Functional transformation applied to the underlying quantity, if the "
            "paper states one (v36+): a SHORT lowercase label such as a log, a "
            "rank, a difference/change, a winsorisation, an industry adjustment, "
            "or an orthogonalisation. Null if the characteristic is used in raw "
            "form. This is the mathematical transform, distinct from `scale_type`, "
            "which is the cross-sectional standardisation applied afterwards."
        ),
    )
    formula: Optional[str] = Field(
        default=None,
        description=(
            "Mathematical definition of the characteristic as the paper states it "
            "(v36+), in the paper's own notation (LaTeX as parsed, or compact "
            "plain notation). Captures what the structured fields cannot: the "
            "operation combining components (a ratio, difference, or product) and "
            "definitions that are not decomposable into component characteristics "
            "at all. Null when the paper gives no explicit definition. Keep it "
            "COMPACT — the stated definition only, not a prose restatement."
        ),
    )
    scale: str = Field(
        description=(
            "Cross-sectional standardisation applied each period, "
            "e.g. 'rank / (N+1) - 0.5' or 'standardised z-score'."
        )
    )
    scale_type: Optional[ScaleType] = Field(
        default=None,
        description=(
            "Structured standardisation type for Stage 2 code dispatch. "
            "Set to 'rank_normalized_half' if the paper applies rank / (N+1) - 0.5 "
            "(maps to [-0.5, 0.5]); 'z_score' for (x-mean)/std; "
            "'none' for no standardisation (e.g. constant instrument); "
            "'other' if a different scheme is used (describe it in scale)."
        ),
    )
    lookback_months: Optional[int] = Field(
        default=None,
        description=(
            "Window length in months used to compute the characteristic "
            "(null if contemporaneous or not stated)."
        ),
    )
    lag_months: int = Field(
        default=1,
        description=(
            "Months the characteristic is lagged before the return period "
            "to prevent look-ahead bias. Typically 1."
        ),
    )
    confidence: Optional[ConfidenceLevel] = Field(
        default=None,
        description=(
            "Extraction confidence: HIGH if explicitly listed in a table or "
            "enumerated list in the retrieved text; MEDIUM if inferred from "
            "prose description; LOW if assumed from domain knowledge or absent "
            "from the retrieved passages."
        ),
    )
    evidence_snippet: Optional[str] = Field(
        default=None,
        description=(
            "Brief verbatim excerpt (≤ 30 words) from the retrieved passages "
            "that directly supports this characteristic's inclusion and parameters. "
            "Used for extraction auditing in the evaluation chapter."
        ),
    )

    @field_validator("lag_months", mode="after")
    @classmethod
    def constant_has_zero_lag(cls, v: int, info) -> int:
        """
        A constant term (a fixed value identical for every asset in every
        period) cannot meaningfully be lagged; enforce lag_months=0.

        Triggers primarily on `representation == "constant"`, which is a closed
        schema value under our control, rather than on the characteristic's
        NAME, which is extracted verbatim and varies by paper ("Constant",
        "Constant term", "Intercept", "Unit vector").  The name check is
        retained as a fallback for papers where the representation was not
        classified.
        """
        representation = (info.data.get("representation") or "").strip().lower()
        if representation == "constant":
            return 0
        name = (info.data.get("name") or "").strip().lower()
        if name in ("constant", "constant term", "intercept", "unit", "ones"):
            return 0
        return v


# ---------------------------------------------------------------------------
# Section 1: Data
# ---------------------------------------------------------------------------

class DataSpecification(BaseModel):
    """
    Universe construction, data source, and sample period.
    """

    data_source: Optional[str] = Field(
        default=None,
        description=(
            "Primary bond return / transaction data source as stated in the paper, "
            "e.g. 'Intercontinental Exchange (ICE)', 'CRSP', 'Bloomberg'. "
            "Extract verbatim from the paper. Do not substitute an implementation "
            "data source that differs from what the paper explicitly names."
        ),
    )
    missing_data_policy: Optional[str] = Field(
        default=None,
        description=(
            "How the paper handles missing characteristic observations (v36+), "
            "as a SHORT lowercase label: for example cross-sectional median or "
            "mean imputation, forward-filling the last observation, setting "
            "missing values to zero after standardisation, or deleting "
            "incomplete observations. Corporate bond panels are heavily "
            "incomplete, so this choice materially affects results and must be "
            "reproduced. Null if the paper does not state a policy."
        ),
    )
    country_filter: Optional[str] = Field(
        default=None,
        description="Country/domicile filter applied to the bond universe.",
    )
    date_range_start: Optional[str] = Field(
        default=None,
        description=(
            "First month of the primary dataset used in the study, ISO format "
            "'YYYY-MM'. Extract the earliest explicitly stated month of the "
            "underlying data. Do NOT infer from estimation windows, lookback "
            "periods, or evaluation periods, and do NOT derive by arithmetic "
            "(e.g. by subtracting a sample-length count from the end date). "
            "This is the dataset start, which may differ from the start of the "
            "estimation sample or the out-of-sample evaluation window. "
            "CRITICAL: preserve month precision exactly as stated. "
            "Example: 'The sample begins in March 2005' → '2005-03', NOT "
            "'2005-01'. The month is part of the verbatim statement and must "
            "not be defaulted to January. "
            "ExtractionPolicy: EXPLICIT — commit null if no explicit start "
            "date is found in the retrieved passages."
        ),
    )
    date_range_end: Optional[str] = Field(
        default=None,
        description=(
            "Last month of the estimation sample, ISO format 'YYYY-MM'. "
            "Extract verbatim from the text — do NOT infer by arithmetic."
        ),
    )
    universe_rules: list[str] = Field(
        default_factory=list,
        description=(
            "Ordered list of bond-level inclusion/exclusion filters, "
            "e.g. ['exclude financial issuers', 'minimum 1 year to maturity']."
        ),
    )


# ---------------------------------------------------------------------------
# Section 2: Characteristics
# ---------------------------------------------------------------------------

class CharacteristicSpecification(BaseModel):
    """
    Full list of bond characteristics used as model inputs or instruments.
    """

    characteristics: list[CharacteristicDef] = Field(
        description="Ordered list of characteristics as defined in the paper."
    )

    @model_validator(mode="after")
    def check_nonempty(self) -> CharacteristicSpecification:
        if not self.characteristics:
            raise ValueError("characteristics list must not be empty.")
        return self

    @property
    def n_characteristics(self) -> int:
        return len(self.characteristics)


# ---------------------------------------------------------------------------
# Section 3: Estimation
# ---------------------------------------------------------------------------

class EstimationSpecification(BaseModel):
    """
    Configuration of the estimation technique and its out-of-sample protocol.

    Field applicability is CONDITIONAL on the estimation technique, which
    `strategy_family` classifies:

      Universal (any technique, including portfolio sorts with no fitted
      model): model_type, strategy_family, estimation_window,
      min_training_periods.

      Iterative estimators only (factor models, EM, penalised regression,
      gradient-based learners): convergence_tol, max_iter.

      Factor models only: n_factors_K, intercept.

      Conditional latent-factor models only: factor_mean_spec.

    A field outside the applicable set for a given technique is null, not
    missing evidence: a portfolio-sort paper legitimately has no factor count.
    """

    model_type: str = Field(
        description=(
            "Model or estimation technique named in the paper, verbatim as a short "
            "label or standard acronym (free text; the paper's own naming)."
        )
    )
    strategy_family: Optional[StrategyFamily] = Field(
        default=None,
        description=(
            "Structured dispatch key for the estimation technique, derived from "
            "model_type. Mirrors the scale / scale_type pattern: model_type holds "
            "the paper's own label, strategy_family holds the closed-vocabulary "
            "category that determines how Stage 2 generates code (a cross-sectional "
            "sort produces structurally different code from a latent-factor model). "
            "Commit null if the technique does not fit any category."
        ),
    )
    n_factors_K: Optional[int] = Field(
        default=None,
        description=(
            "Number of latent or statistical factors K. "
            "Extract if the paper explicitly specifies a number of factors; "
            "return null for models that do not use a factor decomposition "
            "(e.g. OLS, Fama-MacBeth, portfolio sorts) or if the paper does "
            "not state K explicitly. "
            "ExtractionPolicy: EXPLICIT — do not infer K from the model type."
        ),
    )
    intercept: Optional[bool] = Field(
        default=None,
        description=(
            "Whether the model explicitly includes or excludes an intercept / "
            "alpha term, as stated in the paper. "
            "Extract if the paper explicitly addresses this choice "
            "(e.g. 'we impose the zero-alpha restriction', 'we include a "
            "time-varying intercept'). "
            "Return null if the paper does not explicitly discuss the intercept. "
            "ExtractionPolicy: EXPLICIT — do not infer from model type."
        ),
    )
    convergence_tol: Optional[float] = Field(
        default=None,
        description=(
            "Convergence tolerance for iterative estimation algorithms "
            "(e.g. an iterative least-squares or EM algorithm). Extract if "
            "explicitly stated; null otherwise."
        ),
    )
    max_iter: Optional[int] = Field(
        default=None,
        description=(
            "Maximum iterations before declaring non-convergence for "
            "iterative algorithms. Extract if explicitly stated; null otherwise."
        ),
    )
    estimation_window: str = Field(
        description=(
            "OOS estimation scheme: 'expanding', 'rolling', or 'full-sample'."
        )
    )
    min_training_periods: Optional[int] = Field(
        default=None,
        description=(
            "Minimum number of historical months required to train the model "
            "before making its first out-of-sample prediction. "
            "This governs when the estimation loop begins, NOT when the "
            "final portfolio performance is evaluated. "
            "Papers rarely use the term 'burn-in' explicitly; look for any "
            "statement describing the gap between the start of the sample and "
            "the first OOS prediction, regardless of phrasing — e.g. "
            "'the first out-of-sample observation is N months after the start "
            "of our sample', 'we require N months of data before the first "
            "forecast', 'initial training window of N months', or similar. "
            "Null only if no such statement exists."
        ),
    )
    covariance_window_months: Optional[int] = Field(
        default=None,
        description=(
            "Length in months of the window over which the covariance matrix "
            "(or other second-moment input) is estimated (v36+). Required for "
            "portfolio-optimisation strategies, which cannot be implemented "
            "without it, and for any technique estimating covariances or betas "
            "over a rolling window. Null for techniques that do not estimate "
            "second moments (sorts, single-name return regressions)."
        ),
    )
    hyperparameters: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Technique-specific estimation settings that the structured fields "
            "above do not model (v36+): penalty strength and mixing ratio for "
            "penalised regression, tree count / depth / learning rate for "
            "ensembles, architecture and training settings for neural models. "
            "Free-form key-value pairs, mirroring how universe_rules absorbs "
            "arbitrary filter dimensions without a field per dimension. "
            "Portfolio sorts and ordinary least squares normally need none. "
            "Where a paper reports a TUNING PROCEDURE rather than a chosen "
            "value (a search grid with cross-validation), record the procedure "
            "as stated rather than inventing a value. Null if the paper states "
            "no such settings."
        ),
    )
    factor_mean_spec: Optional[str] = Field(
        default=None,
        description=(
            "Applies only when the strategy is estimated with a conditional "
            "latent-factor model that models the dynamics of the factor mean; "
            "null for all other estimation techniques (portfolio sorts, "
            "cross-sectional regressions, machine-learning models). Holds a "
            "short label for the stated factor-mean dynamic. "
            "ExtractionPolicy: EXPLICIT — extract only if the paper states a "
            "factor-mean dynamic; return null otherwise. Do not assume a "
            "default specification."
        ),
    )


# ---------------------------------------------------------------------------
# Section 4: Return construction
# ---------------------------------------------------------------------------

class ReturnConstructionSpecification(BaseModel):
    """
    How raw transaction returns are transformed into the model target variable.
    """

    return_type: str = Field(
        description=(
            "Type of return used as the dependent variable, "
            "e.g. 'credit_excess', 'total_excess', 'log'."
        )
    )
    return_definition: Optional[str] = Field(
        default=None,
        description=(
            "The paper's stated formula for the RAW periodic return "
            "underlying return_type (v38+): how the total return is computed "
            "from prices, accrued interest, and coupon or dividend payments. "
            "Needed for faithful reproduction when the implementation data "
            "does not pre-supply returns. Record compactly in the paper's own "
            "notation. Extract only a stated definition; null otherwise."
        ),
    )
    scaling_method: Optional[str] = Field(
        default=None,
        description=(
            "Normalisation applied to excess returns, e.g. 'DtS' "
            "(duration-times-spread), 'none'."
        ),
    )
    scaling_window_months: Optional[int] = Field(
        default=None,
        description=(
            "Length in months of the historical window over which the scaling "
            "quantity is estimated, when the scaling method is backward-looking "
            "(v36+). Required for trailing-volatility scaling and similar; null "
            "for contemporaneous scaling quantities (a duration-times-spread "
            "product uses current duration and spread, so no window applies) "
            "and null when returns are unscaled."
        ),
    )
    scaling_floor: Optional[float] = Field(
        default=None,
        description=(
            "Floor applied to the scaling denominator to prevent near-zero "
            "division (a small positive constant stated in the paper). "
            "Applies to whichever scaling method the paper uses; null when "
            "returns are unscaled or no floor is stated."
        ),
    )
    hedging_approach: Optional[str] = Field(
        default=None,
        description=(
            "Method used to strip the risk-free rate component, "
            "e.g. 'duration-matched treasury', 'T-bill'."
        ),
    )
    prediction_horizon_months: Optional[int] = Field(
        default=None,
        description=(
            "Horizon in months of the return the model predicts (v36+): the "
            "gap between the signal date and the end of the return being "
            "modelled. NOT the same as rebalancing_freq — a strategy may "
            "rebalance monthly while predicting a longer-horizon return using "
            "overlapping windows, and conflating the two produces an incorrect "
            "backtest. Commit only if the paper states the horizon; null "
            "otherwise, in which case the horizon matches the return frequency."
        ),
    )


# ---------------------------------------------------------------------------
# Section 5: Portfolio construction
# ---------------------------------------------------------------------------

class PortfolioConstructionDef(BaseModel):
    """
    One ADDITIONAL portfolio construction the paper forms from the same
    estimation outputs.

    Papers frequently report more than one systematic strategy built on the
    same estimated model: a characteristic-sorted long-short portfolio and a
    mean-variance (tangency) combination of the estimated factors are the
    common pair. The primary construction lives in
    PortfolioConstructionSpecification (its field paths are preserved so
    artifacts remain comparable across families); each entry here is a
    further construction, equally extracted and equally compiled by Stage 2.
    """

    name: str = Field(
        description=(
            "SHORT snake_case label for this construction, from the paper's "
            "own naming, e.g. 'factor_tangency'."
        )
    )
    construction_type: str = Field(
        description=(
            "How positions are formed: e.g. 'mean_variance_tangency' "
            "(weights proportional to the inverse covariance times the mean "
            "of the inputs), 'equal_weight_combination', or another stated "
            "rule."
        )
    )
    inputs: Optional[str] = Field(
        default=None,
        description=(
            "What the construction combines, e.g. 'estimated factor returns' "
            "or 'characteristic-managed portfolios'. Null if not stated."
        ),
    )
    weighting: Optional[str] = Field(
        default=None,
        description="Weighting scheme within the construction, if stated.",
    )
    estimation_window_months: Optional[int] = Field(
        default=None,
        description=(
            "Window in months over which the construction's own inputs "
            "(e.g. means and covariances) are estimated, if stated."
        ),
    )
    notes: Optional[str] = Field(
        default=None,
        description="Any further stated detail (smoothing, constraints).",
    )


class PortfolioConstructionSpecification(BaseModel):
    """
    Long-short portfolio formation rules.
    """

    signal_definition: Optional[str] = Field(
        default=None,
        description=(
            "The ranking signal used to order assets at formation, as the "
            "paper defines it (v37+): the per-asset quantity computed from the "
            "estimation outputs and/or characteristics on which the sort is "
            "performed. Examples of the KIND of statement sought: a "
            "model-predicted expected return, a fitted loading multiplied by "
            "an estimated factor mean, or a single raw characteristic. Record "
            "it compactly in the paper's own notation. This is the object that "
            "connects the estimation section to the portfolio section: "
            "everything before it constructs the signal, everything after it "
            "converts the signal into returns. Null if the paper does not "
            "state the sort variable explicitly. "
            "ExtractionPolicy: EXPLICIT — do not infer from the model type."
        ),
    )
    formation_type: str = Field(
        description=(
            "Sorting scheme: 'quintile', 'decile', 'tercile', 'top-N', etc."
        )
    )
    long_fraction: float = Field(
        description="Fraction of the universe held long (e.g. 0.2 for top quintile)."
    )
    short_fraction: Optional[float] = Field(
        default=None,
        description=(
            "Fraction of the universe held short (e.g. 0.2 for bottom quintile). "
            "NULL for a long-only strategy, which has no short leg (v36+). Do "
            "not record 0.0 to mean 'no short leg': null distinguishes a "
            "long-only design from a long-short design with an empty short "
            "position."
        )
    )
    rebalancing_freq: str = Field(
        description="Portfolio rebalancing frequency: 'monthly', 'quarterly', etc."
    )
    weighting: Optional[str] = Field(
        default=None,
        description=(
            "Within-leg weighting scheme: 'equal', 'value', 'signal', etc. "
            "Null if not stated."
        ),
    )
    additional_constructions: Optional[list[PortfolioConstructionDef]] = Field(
        default=None,
        description=(
            "Further systematic strategies the paper forms from the same "
            "estimation outputs (v38+), beyond the primary construction "
            "described by the fields above — for example a mean-variance "
            "combination of the estimated factors reported alongside a "
            "characteristic sort. Each entry is compiled by Stage 2 like the "
            "primary. Null when the paper forms only one strategy."
        ),
    )
    portfolio_constraints: Optional[list[str]] = Field(
        default=None,
        description=(
            "Constraints applied when FORMING the portfolio, as short lowercase "
            "labels (v36+). Distinct from data_specification.universe_rules, "
            "which filter the eligible set BEFORE formation: a constraint "
            "shapes the resulting positions. Common cases in corporate bond "
            "research are neutralisation along a risk dimension (so that the "
            "long-short spread is not dominated by that exposure) and limits on "
            "trading. Examples of label form: 'duration_neutral', "
            "'rating_neutral', 'sector_neutral', 'turnover_limit'. Null if the "
            "paper states no formation constraints."
        ),
    )


# ---------------------------------------------------------------------------
# Section 6: Evaluation
# ---------------------------------------------------------------------------

class MetricDef(BaseModel):
    """
    One evaluation metric reported by the paper.

    Each metric carries its class alongside its name.  The name preserves the paper's own label
    (normalised to a short snake_case token); metric_type is the structured
    dispatch key indicating what the metric must be computed from.
    """

    name: str = Field(
        description=(
            "SHORT snake_case label for the metric, using the paper's own "
            "naming. Prefix with 'OOS_' when reported out-of-sample, so "
            "in-sample and out-of-sample variants remain distinguishable."
        )
    )
    metric_type: Optional[MetricType] = Field(
        default=None,
        description=(
            "Class of the metric: prediction_accuracy, portfolio_performance, "
            "pricing, or signal_quality. Null if the metric does not fit any "
            "of these classes."
        ),
    )


class EvaluationSpecification(BaseModel):
    """
    Out-of-sample evaluation window and performance metric definitions.
    """

    oos_start_date: Optional[str] = Field(
        default=None,
        description=(
            "Start of the explicitly reported out-of-sample evaluation period "
            "used for the extracted strategy specification, ISO format 'YYYY-MM'. "
            "Extract from a date range explicitly stated in the paper's performance "
            "table headers or footnotes, e.g. 'the evaluation period is October "
            "2007 to June 2018' → '2007-10'. "
            "ExtractionPolicy: SELECTION — two candidate dates often coexist: "
            "(a) the first possible OOS prediction month (sample start + burn-in, "
            "sometimes derivable from min_training_periods) and (b) the evaluation "
            "window start stated in the performance tables. This field requests (b). "
            "CRITICAL: do NOT derive by arithmetic from sample start + "
            "min_training_periods — that is the estimation burn-in end, not the "
            "evaluation window. Leave null if no explicit evaluation window start "
            "is stated in the retrieved table headers or footnotes."
        ),
    )
    oos_window_type: str = Field(
        description="OOS evaluation scheme matching estimation_window."
    )
    performance_metrics: list[MetricDef] = Field(
        default_factory=list,
        description=(
            "Evaluation metrics reported in the paper, each with its name and "
            "class (v36+). Typed so Stage 2 knows what each metric must be "
            "computed from: prediction accuracy needs forecast and realised "
            "returns, portfolio performance needs a portfolio return series, "
            "pricing needs benchmark regressions, signal quality needs signal "
            "and forward-return series."
        ),
    )
    transaction_cost_bps: Optional[float] = Field(
        default=None,
        description=(
            "One-way transaction cost assumption in basis points used to "
            "compute net performance, as stated in the paper."
        ),
    )
    benchmark: Optional[str] = Field(
        default=None,
        description=(
            "Benchmark used in R² denominator: 'zero' (Campbell-Thompson), "
            "'mean', or other."
        ),
    )


# ---------------------------------------------------------------------------
# Root model
# ---------------------------------------------------------------------------

class StrategySpec(BaseModel):
    """
    Complete strategy specification extracted from a source paper.

    Assembles all six schema sections into a single validated document.
    Serialise with spec.model_dump_json(indent=2).
    """

    strategy_name: str = Field(
        description="Short human-readable name for this strategy."
    )
    source_paper: str = Field(
        description=(
            "Full citation of the source document, "
            "e.g. 'Author, Author, and Author (Year)'."
        )
    )
    document_metadata: Optional[DocumentMetadata] = Field(
        default=None,
        description=(
            "Structured bibliographic metadata. Populated alongside source_paper "
            "to give Stage 2 programmatic access to title, authors, year, and DOI "
            "without parsing the free-text citation string."
        ),
    )
    extraction_notes: Optional[str] = Field(
        default=None,
        description=(
            "Free-text notes on ambiguities or assumptions made during "
            "extraction."
        ),
    )

    data_specification: DataSpecification
    characteristic_specification: CharacteristicSpecification
    estimation_specification: EstimationSpecification
    return_construction_specification: ReturnConstructionSpecification
    portfolio_construction_specification: PortfolioConstructionSpecification
    evaluation_specification: EvaluationSpecification
