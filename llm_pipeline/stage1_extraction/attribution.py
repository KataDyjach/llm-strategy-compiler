"""
attribution.py — semantic attribution layer.

Implements chunk-ID attribution with two-track verification:

  1. The LLM reports, per field, which retrieved chunk(s) supported each
     committed value (a separate "citations" object in its output; the
     StrategySpec IR itself is untouched).
  2. Deterministic verification per citation:
       - sentence-scoped lexical check: one sentence of the cited text must
         contain both the field's anchor and the value statement;
       - NLI entailment: a cross-encoder scores the templated claim against
         the cited chunk text as sole premise (graceful fallback to None if
         the model is unavailable).
  3. Verdicts: agreement between tracks settles a label; disagreements form
     the human calibration set.

REPORT-ONLY: `would_enforce` records what enforcement would do
(null an EXPLICIT-policy field whose citation fails verification, or which
is non-null but uncited) without doing it.  Enforcement activation is gated
on calibration against a human-adjudicated sample.
"""

from __future__ import annotations

import re
from typing import Any, Iterator, Optional

from llm_pipeline.stage1_extraction.schema import (
    CitationRecord,
    ExtractionPolicy,
    FIELD_METADATA,
    StrategySpec,
)
from llm_pipeline.stage1_extraction.chunking import Chunk
from llm_pipeline.stage1_extraction.provenance import (
    _months_value_variants,
    _value_match_variants,
)

# Verification thresholds (provisional until calibration; raw scores are
# always stored, so recalibration re-labels without re-running).
NLI_ENTAIL_HI = 0.80
NLI_ENTAIL_LO = 0.20

# Characteristic-name abbreviations that would break naive sentence
# splitting ("Mom. 6m" splits at "Mom.").  Protected before splitting.
_ABBREV_PROTECT = [("Mom.", "Mom"), ("mom.", "mom")]

_CHAR_PATH_RE = re.compile(r"^characteristic\[(.+)\]\.(\w+)$")

# Number words for K-style claims ("five factors").
_NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
              6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}

_MONTH_NAMES = {
    "01": "January", "02": "February", "03": "March", "04": "April",
    "05": "May", "06": "June", "07": "July", "08": "August",
    "09": "September", "10": "October", "11": "November", "12": "December",
}


def _iso_to_prose(value: str) -> str:
    m = re.match(r"^(\d{4})-(\d{2})$", str(value))
    if not m:
        return str(value)
    return f"{_MONTH_NAMES.get(m.group(2), m.group(2))} {m.group(1)}"


def split_sentences(text: str) -> list[str]:
    """Split chunk text into sentences, protecting known abbreviations."""
    for src, dst in _ABBREV_PROTECT:
        text = text.replace(src, dst)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# ---------------------------------------------------------------------------
# Claim templates and lexical anchors
#
# Scalar fields: template + anchor terms (any must appear in the supporting
# sentence). Characteristic sub-fields: the anchor is the characteristic
# name itself. Fields without a template are recorded UNSCORED for the
# claim/lexical track (NLI can still score a generic claim when available).
# ---------------------------------------------------------------------------

_SCALAR_TEMPLATES: dict[str, tuple[str, list[str]]] = {
    "data_specification.date_range_start": (
        "The data sample begins in {prose_value}.", ["sample", "data"]),
    "data_specification.date_range_end": (
        "The data sample ends in {prose_value}.", ["sample", "data"]),
    "evaluation_specification.oos_start_date": (
        "The out-of-sample evaluation period begins in {prose_value}.",
        ["out-of-sample", "oos", "sample", "evaluation"]),
    "evaluation_specification.transaction_cost_bps": (
        "One-way transaction costs of {value} basis points are applied.",
        ["cost", "bps", "basis"]),
    "return_construction_specification.scaling_floor": (
        "The DtS scaling denominator is floored at {value}.",
        ["floor", "dts", "set at", "denominator"]),
    "estimation_specification.min_training_periods": (
        "The first out-of-sample observation occurs {value} months after the "
        "start of the sample.", ["months", "training", "window", "initial", "sample"]),
    "estimation_specification.n_factors_K": (
        "The model uses {value} factors.", ["factor"]),
    "estimation_specification.intercept": (
        "The model imposes a zero-alpha restriction (no intercept).",
        ["zero-alpha", "intercept", "alpha"]),
    # Procedural fields.  These describe HOW the strategy operates
    # rather than a measured quantity.  Their values are short labels that
    # rarely appear verbatim in prose ("monthly" does, "dts_scaling" does
    # not), so the lexical track abstains on most of them and the NLI track
    # decides — the same division already used for boolean fields.  Including
    # them raises verification coverage from scalar parameters alone to the
    # procedural specification as well.
    "portfolio_construction_specification.rebalancing_freq": (
        "The portfolio is rebalanced {value}.",
        ["rebalanc", "reconstitut", "formed", "updated"]),
    "portfolio_construction_specification.weighting": (
        "Positions within each leg of the portfolio are {value}-weighted.",
        ["weight", "weighted", "allocation"]),
    "data_specification.missing_data_policy": (
        "Missing characteristic observations are handled by {value}.",
        ["missing", "impute", "imputed", "fill", "unavailable", "absent"]),
    "return_construction_specification.scaling_method": (
        "Returns are scaled using {value}.",
        ["scale", "scaled", "scaling", "normalis", "normaliz", "divided"]),
    "return_construction_specification.scaling_window_months": (
        "The scaling quantity is estimated over a window of {value} months.",
        ["scale", "scaled", "scaling", "window", "estimated"]),
    "estimation_specification.covariance_window_months": (
        "The covariance matrix is estimated over a window of {value} months.",
        ["covariance", "second moment", "beta", "window", "estimated"]),
    "return_construction_specification.prediction_horizon_months": (
        "The model predicts returns over a horizon of {value} months.",
        ["horizon", "predict", "forecast", "ahead", "future"]),
    "estimation_specification.estimation_window": (
        "The model is estimated using an {value} window.",
        ["window", "estimat", "expanding", "rolling", "recursiv"]),
    # Label-valued fields.  Values are closed-vocabulary labels
    # ("latent_factor", "duration_matched") that never appear verbatim in
    # prose, so without a template these fields are UNSCORED by both tracks
    # and surface as unverifiable_consumed on every adjudication sheet.  The
    # template renders the label as prose (underscores to spaces; fractions to
    # percentages — see _LABEL_VALUED_SCALARS / _FRACTION_VALUED_SCALARS in
    # build_claim), so the NLI track can score the assertion; the lexical
    # track scores it only when the value variants happen to appear.  Field
    # names and sentence frames are schema-derived, not paper-specific.
    "estimation_specification.model_type": (
        "The estimation methodology used is {prose_value}.",
        ["model", "methodology", "specification", "estimat"]),
    "estimation_specification.strategy_family": (
        "The strategy is built on a {prose_value} model.",
        ["strategy", "model", "factor", "approach"]),
    "evaluation_specification.benchmark": (
        "Predictive accuracy is measured against a {prose_value} benchmark.",
        ["benchmark", "r2", "r-squared", "relative to", "against"]),
    "evaluation_specification.oos_window_type": (
        "Out-of-sample estimation uses a {prose_value} window.",
        ["window", "expanding", "rolling", "recursiv", "re-estimat"]),
    "portfolio_construction_specification.formation_type": (
        "Portfolios are formed as a {prose_value}.",
        ["portfolio", "sort", "quintile", "decile", "spread", "formed"]),
    "portfolio_construction_specification.long_fraction": (
        "The long leg holds the top {prose_value} of assets.",
        ["long", "top", "highest", "quintile", "decile"]),
    "portfolio_construction_specification.short_fraction": (
        "The short leg holds the bottom {prose_value} of assets.",
        ["short", "bottom", "lowest", "quintile", "decile"]),
    "return_construction_specification.hedging_approach": (
        "Bond returns are hedged using a {prose_value} hedge.",
        ["hedge", "hedged", "duration", "matched", "risk-free"]),
    "return_construction_specification.return_type": (
        "The returns studied are {prose_value}s.",
        ["return", "excess", "hedged", "total"]),
    # The paper states this in prose ("lambda is the average factor return
    # estimated up to date t"); without a template the field would be
    # invisible to verification. The claim renders the label so NLI can
    # match the defining sentence.
    "estimation_specification.factor_mean_spec": (
        "The expected factor return is estimated as a {prose_value} "
        "(the average factor return over the training window).",
        ["average", "mean", "factor return", "lambda", "risk premi",
         "expected"]),
}

#: Fields whose value is a closed-vocabulary label rendered as prose by
#: replacing underscores with spaces ("duration_matched" -> "duration
#: matched").  Schema-derived: any paper's extraction commits the same labels.
_LABEL_VALUED_SCALARS = {
    "estimation_specification.model_type",
    "estimation_specification.strategy_family",
    "estimation_specification.estimation_window",
    "evaluation_specification.benchmark",
    "evaluation_specification.oos_window_type",
    "portfolio_construction_specification.formation_type",
    "return_construction_specification.hedging_approach",
    "return_construction_specification.return_type",
    "return_construction_specification.scaling_method",
    "estimation_specification.factor_mean_spec",
}

#: Fields whose float value is a portfolio fraction, rendered as a percentage
#: ("0.2" -> "20%").  The n-tile words are finance-generic, not KPP-specific.
_FRACTION_VALUED_SCALARS = {
    "portfolio_construction_specification.long_fraction",
    "portfolio_construction_specification.short_fraction",
}

_FRACTION_NTILE_WORDS = {0.5: "half", 0.25: "quartile", 0.2: "quintile",
                         0.1: "decile"}

# Composite claims: assertions that are RELATIONAL — they hold between
# several fields rather than stating one value — and therefore have no
# (field, value) pair to match.  Verified by NLI only; the lexical track
# cannot express them.  Keyed by a synthetic field path so they appear in the
# citation report alongside ordinary records.
_COMPOSITE_CLAIMS: dict[str, tuple[str, list[str]]] = {
    "portfolio_construction_specification.__formation_rule__": (
        "The strategy holds a long position in the highest-ranked assets and a "
        "short position in the lowest-ranked assets, sorted into {formation_type} "
        "groups.",
        ["long", "short", "sort", "rank", "portfolio", "spread"]),
    "characteristic_specification.__standardisation_rule__": (
        "Characteristics are standardised cross-sectionally within each period "
        "before they are used.",
        ["standardis", "standardiz", "rank", "normalis", "normaliz",
         "cross-section", "each month", "each period"]),
}

_MONTHS_SUBFIELDS = {"lookback_months", "lag_months"}


def build_claim(field_path: str, value: Any) -> Optional[str]:
    """Deterministic natural-language claim for a (field, value) pair."""
    if value is None:
        return None
    m = _CHAR_PATH_RE.match(field_path)
    if m:
        name, sub = m.group(1), m.group(2)
        if sub == "lookback_months":
            return f"The characteristic '{name}' is computed over a lookback window of {value} months."
        if sub == "lag_months":
            return f"The characteristic '{name}' is lagged by {value} months."
        if sub == "formula":
            # Committed formulas become verifiable assertions. A formula
            # composed from a characteristic's NAME (as for Spread-to-D2D)
            # is invisible to verification without a claim for the formula
            # field; NLI can check this sentence against the defining
            # passage, which is exactly where a name-derived formula finds
            # no support. Lexical variants are
            # deliberately empty (NLI-only), since a formula's wording never
            # matches the paper's prose verbatim.
            return f"The characteristic '{name}' is defined as: {value}."
        return None
    entry = _SCALAR_TEMPLATES.get(field_path)
    if entry is None:
        return None
    template, _ = entry
    if field_path == "estimation_specification.n_factors_K":
        word = _NUM_WORDS.get(int(value))
        rendered = f"{value}" + (f" ({word})" if word else "")
        return template.format(value=rendered, prose_value=rendered)
    if field_path in _LABEL_VALUED_SCALARS:
        prose = str(value).replace("_", " ")
        return template.format(value=value, prose_value=prose)
    if field_path in _FRACTION_VALUED_SCALARS:
        try:
            prose = f"{float(value):.0%}"
        except (TypeError, ValueError):
            return None
        return template.format(value=value, prose_value=prose)
    return template.format(value=value, prose_value=_iso_to_prose(value))


# Scalar fields whose integer value is a month count (stated as "N months"),
# not a basis-point or unitless quantity.
_MONTH_VALUED_SCALARS = {"estimation_specification.min_training_periods"}


def _value_statement_variants(field_path: str, value: Any) -> list[str]:
    """Textual forms in which the value could be stated, lowercase."""
    m = _CHAR_PATH_RE.match(field_path)
    if m and m.group(2) == "formula":
        return []  # formula claims are NLI-only; prose never states them verbatim
    if (m and m.group(2) in _MONTHS_SUBFIELDS) or field_path in _MONTH_VALUED_SCALARS:
        return _months_value_variants(int(value)) if isinstance(value, int) and value > 0 else []
    if field_path == "estimation_specification.n_factors_K":
        k = int(value)
        forms = [f"{k} factors", f"{k}-factor", f"{k} factor"]
        w = _NUM_WORDS.get(k)
        if w:
            forms += [f"{w} factors", f"{w}-factor", f"{w} factor"]
        return forms
    if isinstance(value, bool):
        return []  # boolean claims are NLI-only
    if field_path in _LABEL_VALUED_SCALARS:
        # "duration_matched" may appear as "duration matched" or
        # "duration-matched"; the raw label itself never appears in prose.
        s = str(value).lower()
        return sorted({s.replace("_", " "), s.replace("_", "-")})
    if field_path in _FRACTION_VALUED_SCALARS:
        try:
            f = float(value)
        except (TypeError, ValueError):
            return []
        forms = [f"{f:.0%}", f"{f * 100:.0f} percent"]
        word = _FRACTION_NTILE_WORDS.get(round(f, 4))
        if word:
            forms.append(word)
        return forms
    variants = _value_match_variants(value)
    if not variants and value is not None:
        s = str(value).lower()
        if len(s) >= 3:
            variants = [s]
    return variants


def _anchor_terms(field_path: str) -> list[str]:
    m = _CHAR_PATH_RE.match(field_path)
    if m:
        # the characteristic name, punctuation-normalised
        name = m.group(1)
        for src, dst in _ABBREV_PROTECT:
            name = name.replace(src, dst)
        return [name.lower()]
    entry = _SCALAR_TEMPLATES.get(field_path)
    return entry[1] if entry else []


# ---------------------------------------------------------------------------
# Stated-restriction fields
#
# Some fields record an explicit *filtering operation* applied to the universe,
# not a property of the data.  country_filter is the first instance: a value
# is legitimate only if the document states a restriction on that dimension
# (e.g. "we restrict to US-domiciled issuers"), NOT merely because the
# dimension is mentioned (e.g. the data source is a set of US indices).  This
# requires a NEGATIVE check — verify a filtering statement exists — which is
# structurally different from the value-window checks above.  Generalisable:
# the registry maps a field to the vocabulary of its universe dimension;
# restriction verbs are shared across dimensions.
# ---------------------------------------------------------------------------

_RESTRICTION_VERBS = (
    "restrict", "exclude", "limit", "retain", "drop", "remove", "require",
    "confine", "keep only", "only include", "only bonds", "only issuers",
    "filtered to", "we keep", "we include only",
)

# Dimension vocabulary for country_filter.  Deliberately excludes the bare
# token "us": after lowercasing it collides with the English pronoun ("allows
# us to", "requires us to"), which co-occurs with restriction verbs constantly
# and produced a false positive on the evaluation paper.  Unambiguous country
# references only: "u.s." (the period distinguishes it from the pronoun),
# "united states", "non-us", and domicile/nationality terms.
_STATED_FILTER_FIELDS: dict[str, tuple[str, ...]] = {
    "data_specification.country_filter": (
        "countr", "domicile", "domiciled", "nationality", "incorporated in",
        "united states", "u.s.", "non-us", "us-domiciled",
    ),
}


def stated_filter_supported(field_path: str, value: Any,
                            all_texts: list[str]) -> Optional[bool]:
    """
    Negative check for stated-restriction fields.

    Returns True if some sentence in the document applies a restriction verb
    to the field's universe dimension (a genuine filtering statement); False
    if the value is non-null but no such statement exists anywhere
    (over-attribution: a property of the data recorded as a stated filter);
    None if the field is not a stated-restriction field.
    """
    dims = _STATED_FILTER_FIELDS.get(field_path)
    if dims is None or value is None:
        return None
    for text in all_texts:
        for sentence in split_sentences(text):
            s = sentence.lower()
            if any(d in s for d in dims) and any(v in s for v in _RESTRICTION_VERBS):
                return True
    return False


def lexical_supported(field_path: str, value: Any, cited_texts: list[str]) -> Optional[bool]:
    """
    Sentence-scoped lexical verification: True if any single sentence of any
    cited chunk contains both a field anchor and a value statement.  None if
    the field has no lexical template (e.g. booleans).
    """
    anchors = _anchor_terms(field_path)
    variants = _value_statement_variants(field_path, value)
    if not anchors or not variants:
        return None

    # N-M momentum notation ("6-2 momentum") states both window (N) and lag
    # (M) explicitly; accept it as a value statement for months sub-fields.
    nm_pattern = None
    m = _CHAR_PATH_RE.match(field_path)
    if m and m.group(2) == "lookback_months":
        nm_pattern = re.compile(rf"(?<!\d){int(value)}\s*[-−–]\s*\d")
    elif m and m.group(2) == "lag_months":
        nm_pattern = re.compile(rf"\d\s*[-−–]\s*{int(value)}(?!\d)")

    for text in cited_texts:
        for sentence in split_sentences(text):
            s = sentence.lower()
            if not any(a in s for a in anchors):
                continue
            if any(v in s for v in variants):
                return True
            if nm_pattern is not None and nm_pattern.search(s):
                return True
    return False


# ---------------------------------------------------------------------------
# NLI entailment scoring
# ---------------------------------------------------------------------------

class NLIScorer:
    """
    Cross-encoder NLI entailment scorer.  Lazily loads the model; if the
    dependency or weights are unavailable the scorer reports None scores and
    the report degrades gracefully to the lexical track.
    """

    DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-base"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None
        self._failed = False

    def _load(self):
        if self._model is None and not self._failed:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
            except Exception as exc:  # missing dependency, no weights, offline
                print(f"[ATTRIBUTION] NLI model unavailable ({exc}); "
                      f"falling back to lexical-only verification.")
                self._failed = True
        return self._model

    def entailment(self, premise: str, hypothesis: str) -> Optional[float]:
        model = self._load()
        if model is None:
            return None
        import numpy as np
        logits = model.predict([(premise, hypothesis)])[0]
        # nli-deberta-v3 label order: contradiction, entailment, neutral
        exp = np.exp(logits - np.max(logits))
        probs = exp / exp.sum()
        return float(probs[1])


# ---------------------------------------------------------------------------
# Report construction
# ---------------------------------------------------------------------------

_IDX_PATH_RE = re.compile(
    r"^characteristic_specification\.characteristics\[(\d+)\]\.(\w+)$")
_DOTTED_CHAR_RE = re.compile(r"^characteristics?\.(.+)\.(\w+)$")
#: Characteristic sub-fields whose citations are not verified.
#:
#: Verification matches a committed VALUE against the cited passage, which works
#: for numeric windows and fails for descriptive attributes: a standardisation
#: expression, a representation label or a component list does not appear in
#: prose as a matchable string.  Citations for these are recorded nowhere rather
#: than scored as unsupported, since a verification the claim cannot pass is a
#: false negative, not a finding.
#:
#: Inclusion here is therefore the SAFE direction for descriptive fields, which
#: is the opposite of the enumerations in consensus, provenance and
#: compare_runs, where omission silently disables a layer.  derived_from,
#: transformation and formula are listed for that reason.
#: test_skip_subs_covers_descriptive_fields keeps this aligned with the schema.
_SKIP_SUBS = {
    # not values at all
    "evidence_snippet", "encoding_notes", "confidence", "name",
    # descriptive attributes: expressions and labels, not matchable values
    "scale", "scale_type", "representation",
    "derived_from", "transformation", "formula",
}

#: Characteristic sub-fields whose citations ARE verified: the numeric windows,
#: whose values appear in prose in forms _months_value_variants enumerates.
_VERIFIABLE_SUBS = frozenset(
    set(_SKIP_SUBS) ^ {
        "evidence_snippet", "encoding_notes", "confidence", "name",
        "scale", "scale_type", "representation",
        "derived_from", "transformation", "formula",
        "lookback_months", "lag_months",
    }
)


def parse_chunk_ids(raw_ids: list) -> list[int]:
    """
    Parse the chunk identifiers the model reports.  Observed formats:
    46, "46", "046", "chunk 046", "[chunk 046]".  Any digits present are
    taken as the identifier.
    """
    out = []
    for x in raw_ids or []:
        if isinstance(x, int):
            out.append(x)
            continue
        m = re.search(r"(\d+)", str(x))
        if m:
            out.append(int(m.group(1)))
    return out


def normalise_field_path(path: str, spec: StrategySpec) -> Optional[str]:
    """
    Map the path formats the model emits onto canonical field paths.

    Observed variants (v31 first run):
      canonical            characteristic[Name].lookback_months  -> kept
      array index          characteristic_specification.characteristics[16].lookback_months
      dotted name          characteristics.Value-at-risk.lookback_months
      bare characteristic  Mom. 6m log(Spread).lag_months
      bare scalar          oos_start_date

    Returns None for sub-fields that are not value-verifiable
    (evidence_snippet and other descriptive attributes) — those citations
    are recorded nowhere rather than mis-verified.
    """
    chars = spec.characteristic_specification.characteristics
    names = {c.name for c in chars}

    m_char = _CHAR_PATH_RE.match(path)
    if m_char:
        sub = m_char.group(2)
        return path if sub not in _SKIP_SUBS else None

    m = _IDX_PATH_RE.match(path)
    if m:
        idx, sub = int(m.group(1)), m.group(2)
        if sub in _SKIP_SUBS or idx >= len(chars):
            return None
        return f"characteristic[{chars[idx].name}].{sub}"

    m = _DOTTED_CHAR_RE.match(path)
    if m and m.group(1) in names:
        sub = m.group(2)
        if sub in _SKIP_SUBS:
            return None
        return f"characteristic[{m.group(1)}].{sub}"

    # bare characteristic name + sub-field ("Mom. 6m log(Spread).lag_months")
    if "." in path:
        stem, sub = path.rsplit(".", 1)
        if stem in names:
            return None if sub in _SKIP_SUBS else f"characteristic[{stem}].{sub}"

    # canonical section.field
    if "." in path:
        section, field_name = path.split(".", 1)
        if hasattr(spec, section):
            return path

    # bare scalar field name ("oos_start_date")
    for section_obj_name in ("data_specification", "estimation_specification",
                             "return_construction_specification",
                             "portfolio_construction_specification",
                             "evaluation_specification"):
        section_obj = getattr(spec, section_obj_name, None)
        if section_obj is not None and hasattr(section_obj, path):
            return f"{section_obj_name}.{path}"

    return path  # unknown format: keep as-is; value lookup will yield None


def _get_value(field_path: str, spec: StrategySpec) -> Any:
    m = _CHAR_PATH_RE.match(field_path)
    if m:
        for c in spec.characteristic_specification.characteristics:
            if c.name == m.group(1):
                return getattr(c, m.group(2), None)
        return None
    parts = field_path.split(".", 1)
    if len(parts) != 2:
        return None
    section = getattr(spec, parts[0], None)
    return getattr(section, parts[1], None) if section else None


def _policy_of(field_path: str):
    if field_path in FIELD_METADATA:
        return FIELD_METADATA[field_path].extraction_policy
    m = _CHAR_PATH_RE.match(field_path)
    if m:
        generic = f"characteristic_specification.{m.group(2)}"
        if generic in FIELD_METADATA:
            return FIELD_METADATA[generic].extraction_policy
    return None


def _is_explicit_policy(field_path: str) -> bool:
    return _policy_of(field_path) == ExtractionPolicy.EXPLICIT


def _is_enforceable_policy(field_path: str) -> bool:
    """
    Fields whose value may be nulled by enforcement when it has no textual
    support: EXPLICIT (must be stated) and SELECTION (must be chosen from
    stated candidates).  A SELECTION field with no support anywhere means the
    value was fabricated or derived rather than selected — e.g. an OOS start
    date produced by forbidden arithmetic rather than read from the paper's
    reported evaluation window.  INFERENCE-policy and unregistered fields are
    never enforced.
    """
    return _policy_of(field_path) in (
        ExtractionPolicy.EXPLICIT, ExtractionPolicy.SELECTION)


def _verdict(lexical: Optional[bool], nli: Optional[float],
             calibrated: bool = True) -> str:
    """
    Calibrated policy (v31b gold sample, n=14: lexical 13/13, NLI 12/14 with
    both errors false negatives on notation-heavy / indirect premises):

      - lexical is the PRIMARY track: when it speaks, its verdict stands and
        NLI dissent is recorded via the stored score, not the verdict;
      - NLI is decisive only where lexical abstains (booleans, untemplated
        fields), using the 0.8 / 0.2 thresholds, which the gold sample's
        score separation supports (correct verdicts at >=0.888 or <=0.000).

    calibrated=False preserves the pre-calibration behaviour (DISAGREE on
    track conflict) for reproducing the v31b report.
    """
    if lexical is None and nli is None:
        return "UNSCORED"
    if not calibrated and lexical is not None and nli is not None:
        nli_pos = nli >= NLI_ENTAIL_HI
        nli_neg = nli <= NLI_ENTAIL_LO
        if lexical and nli_pos:
            return "SUPPORTED"
        if (not lexical) and nli_neg:
            return "UNSUPPORTED"
        return "DISAGREE"
    if lexical is not None:
        return "SUPPORTED" if lexical else "UNSUPPORTED"
    # lexical is None here, so nli must be non-None: the both-None case
    # returned UNSCORED above.  Stated explicitly rather than left implicit,
    # so a future edit to the guard above cannot silently produce a
    # None comparison here.
    assert nli is not None
    if nli >= NLI_ENTAIL_HI:
        return "SUPPORTED"
    if nli <= NLI_ENTAIL_LO:
        return "UNSUPPORTED"
    return "DISAGREE"


def _iter_enforceable_nonnull_fields(
    spec: StrategySpec,
) -> Iterator[tuple[str, Any]]:
    """
    Yield (field_path, value) for every non-null field under EXPLICIT policy.

    The return annotation matters: callers pass field_path straight into
    CitationRecord and build_claim, both of which require str.  Without it the
    yielded path is inferred loosely and a None could reach them unnoticed.
    """
    for fp in FIELD_METADATA:
        if not _is_enforceable_policy(fp):
            continue
        if fp.startswith("characteristic_specification."):
            sub = fp.split(".", 1)[1]
            if sub in _MONTHS_SUBFIELDS:
                for c in spec.characteristic_specification.characteristics:
                    v = getattr(c, sub, None)
                    if v is not None:
                        yield f"characteristic[{c.name}].{sub}", v
            continue
        v = _get_value(fp, spec)
        if v is not None:
            yield fp, v


def build_citation_report(
    citations: dict[str, list[int]],
    spec: StrategySpec,
    chunks: list[Chunk],
    nli: Optional[NLIScorer] = None,
) -> list[CitationRecord]:
    """
    Construct the v31 semantic attribution report.

    One record per cited field (verified via both tracks), plus one UNCITED
    record per non-null EXPLICIT field the model did not cite — the case
    enforcement exists for: a committed value the model itself could not
    attribute to any passage.
    """
    by_index = {c.index: c for c in chunks}
    records: list[CitationRecord] = []
    cited_paths = set()

    for raw_path, chunk_ids in citations.items():
        field_path = normalise_field_path(raw_path, spec)
        if field_path is None:
            continue  # non-verifiable sub-field (e.g. evidence_snippet)
        if field_path in _STATED_FILTER_FIELDS:
            continue  # handled by the dedicated stated-filter sweep below
        ids = parse_chunk_ids(chunk_ids)
        value = _get_value(field_path, spec)
        cited_paths.add(field_path)
        if value is None:
            records.append(CitationRecord(
                field_path=field_path, value=None, reported_chunk_ids=ids,
                verdict="UNSCORED"))
            continue
        all_texts = [c.text for c in chunks]
        texts = [by_index[i].text for i in ids if i in by_index]
        if not texts:
            # A citation whose identifiers could not be resolved is a missing
            # citation, not a failed verification. Two-condition rule: consult
            # the global audit before marking enforceable.
            g = lexical_supported(field_path, value, all_texts)
            records.append(CitationRecord(
                field_path=field_path, value=value, reported_chunk_ids=ids,
                claim=build_claim(field_path, value), verdict="UNCITED",
                global_supported=g,
                would_enforce=(_is_enforceable_policy(field_path) and g is False),
            ))
            continue
        claim = build_claim(field_path, value)
        lex = lexical_supported(field_path, value, texts)
        score = None
        if nli is not None and claim:
            scores = [nli.entailment(t[:2000], claim) for t in texts]
            # Multi-hop evidence: a definition may be distributed across several
            # cited passages (a paragraph plus an equation plus a table note),
            # in which case no single premise entails the claim but their union
            # does.  Score the concatenation as an additional premise so joint
            # support is recognised.  Scoring each chunk alone is retained, so
            # single-passage support is unaffected.
            if len(texts) > 1:
                joint = " ".join(t[:1200] for t in texts)[:2000]
                scores.append(nli.entailment(joint, claim))
            valid = [s for s in scores if s is not None]
            score = max(valid) if valid else None
        verdict = _verdict(lex, score)
        # Global audit only when the citation fails: distinguishes miscitation
        # (support exists elsewhere → keep value, flag citation) from
        # fabrication (no support anywhere → enforceable).
        g = None
        if verdict == "UNSUPPORTED":
            g = lexical_supported(field_path, value, all_texts)
        records.append(CitationRecord(
            field_path=field_path, value=value, reported_chunk_ids=ids,
            claim=claim, lexical_supported=lex, nli_entailment=score,
            verdict=verdict, global_supported=g,
            would_enforce=(verdict == "UNSUPPORTED"
                           and _is_enforceable_policy(field_path)
                           and g is False),
        ))

    # Non-null enforceable-policy fields with no citation reported
    all_texts = [c.text for c in chunks]
    for field_path, value in _iter_enforceable_nonnull_fields(spec):
        if field_path in cited_paths or field_path in _STATED_FILTER_FIELDS:
            continue
        g = lexical_supported(field_path, value, all_texts)
        records.append(CitationRecord(
            field_path=field_path, value=value, reported_chunk_ids=[],
            claim=build_claim(field_path, value),
            verdict="UNCITED", global_supported=g,
            would_enforce=(g is False),
        ))

    # List-valued fields: universe rules and portfolio constraints are
    # lists whose ENTRIES are already natural-language assertions, so no claim
    # template is needed — the entry itself is the claim.  Each entry is
    # verified separately against the evidence pool, because a specification
    # may state three filters of which the model invented one.  Never
    # enforced: nulling a single list entry is not a defined operation.
    _list_fields = [
        ("data_specification.universe_rules",
         spec.data_specification.universe_rules or []),
        ("portfolio_construction_specification.portfolio_constraints",
         spec.portfolio_construction_specification.portfolio_constraints or []),
    ]
    for base_path, entries in _list_fields:
        for i, entry in enumerate(entries):
            entry_text = str(entry).strip()
            if not entry_text:
                continue
            # Evidence pool: chunks sharing substantive words with the entry.
            words = [w for w in re.findall(r"[a-z]{5,}", entry_text.lower())][:6]
            pool = [c.text for c in chunks
                    if sum(w in c.text.lower() for w in words) >= 2][:3]
            score = None
            if nli is not None and pool:
                joint = " ".join(t[:900] for t in pool)[:2000]
                score = nli.entailment(joint, entry_text)
            records.append(CitationRecord(
                field_path=f"{base_path}[{i}]",
                value=entry_text,
                reported_chunk_ids=[],
                claim=entry_text,
                lexical_supported=None,
                nli_entailment=score,
                verdict=_verdict(None, score),
                would_enforce=False,
            ))

    # Composite (relational) claims: procedural assertions that hold
    # between fields rather than stating one value, so they have no scalar to
    # match and the lexical track cannot express them.  Scored by NLI over the
    # full evidence pool for the relevant section.  Recorded as UNSCORED when
    # no NLI scorer is available, rather than silently omitted.
    for comp_path, (template, anchors) in _COMPOSITE_CLAIMS.items():
        section = comp_path.split(".", 1)[0]
        if section == "portfolio_construction_specification":
            ft = spec.portfolio_construction_specification.formation_type
            if not ft:
                continue
            claim = template.format(formation_type=ft)
        else:
            claim = template
        # Evidence pool: chunks whose text mentions any anchor term, capped so
        # the premise stays within the scorer's useful length.
        pool = [c.text for c in chunks
                if any(a in c.text.lower() for a in anchors)][:4]
        score = None
        if nli is not None and pool:
            joint = " ".join(t[:900] for t in pool)[:2000]
            score = nli.entailment(joint, claim)
        verdict = _verdict(None, score)
        records.append(CitationRecord(
            field_path=comp_path, value=None, reported_chunk_ids=[],
            claim=claim, lexical_supported=None, nli_entailment=score,
            verdict=verdict,
            would_enforce=False,  # relational claims are never enforced
        ))

    # Stated-restriction fields: negative check over the whole document.
    # A non-null value is enforceable when no filtering statement for the
    # field's dimension exists anywhere — over-attribution. The correction is
    # automated and paper-agnostic (no manual override for country_filter).
    for field_path in _STATED_FILTER_FIELDS:
        value = _get_value(field_path, spec)
        if value is None:
            continue
        g = stated_filter_supported(field_path, value, all_texts)
        records.append(CitationRecord(
            field_path=field_path, value=value, reported_chunk_ids=[],
            claim=f"The universe is restricted by a stated filter on this "
                  f"dimension (value: {value!r}).",
            global_supported=g,
            verdict="SUPPORTED" if g else "UNSUPPORTED",
            would_enforce=(g is False),
        ))

    return records


def apply_enforcement(
    spec: StrategySpec, records: list[CitationRecord]
) -> tuple[StrategySpec, int]:
    """
    Apply the calibrated two-condition enforcement: reset to null every field
    whose record has would_enforce=True (EXPLICIT policy; cited-chunk
    verification failed or absent; global audit found no support anywhere).

    Returns a NEW StrategySpec (deep copy; the extracted spec is never
    mutated) and the number of fields nulled.  Marks enforcement_applied on
    the affected records.
    """
    enforced = spec.model_copy(deep=True)
    n = 0
    for r in records:
        if not r.would_enforce:
            continue
        m = _CHAR_PATH_RE.match(r.field_path)
        if m:
            for c in enforced.characteristic_specification.characteristics:
                if c.name == m.group(1):
                    setattr(c, m.group(2), None)
                    r.enforcement_applied = True
                    n += 1
        else:
            parts = r.field_path.split(".", 1)
            section = getattr(enforced, parts[0], None)
            if section is not None and hasattr(section, parts[1]):
                setattr(section, parts[1], None)
                r.enforcement_applied = True
                n += 1
    return enforced, n


# ---------------------------------------------------------------------------
# Calibration sheet
# ---------------------------------------------------------------------------

def synthetic_negative_check(
    spec: StrategySpec,
    chunks: list[Chunk],
    nli: Optional["NLIScorer"] = None,
    n_pairs: int = 12,
    seed: int = 0,
) -> dict:
    """
    Measure the verifier's false-positive rate without human adjudication.

    Pairs each templated claim with a chunk drawn from an UNRELATED part of
    the document — one containing none of the claim's anchor terms — so
    non-entailment is true by construction.  Any pair the verifier marks as
    supported is a false positive.

    This complements the human-adjudicated calibration set rather than
    replacing it: adjudication measures accuracy on genuinely difficult
    cases, whereas these pairs measure the failure mode that matters most
    operationally — a fabricated value being marked supported, which would
    let enforcement pass an unsupported field.

    Deterministic given the seed, so the figure is comparable across runs.
    """
    import random

    rng = random.Random(seed)
    claims: list[tuple[str, str, list[str]]] = []
    for fp, (_tmpl, anchors) in _SCALAR_TEMPLATES.items():
        value = _get_value(fp, spec)
        claim = build_claim(fp, value)
        if claim:
            claims.append((fp, claim, anchors))
    if not claims or not chunks:
        return {"pairs_tested": 0, "false_positives": 0, "false_positive_rate": None}

    rng.shuffle(claims)
    tested = 0
    false_positives = 0
    details: list[str] = []

    for fp, claim, anchors in claims[:n_pairs]:
        # An unrelated chunk: contains none of the field's anchor terms, so it
        # cannot legitimately support the claim.
        candidates = [
            c for c in chunks
            if not any(a in c.text.lower() for a in anchors) and len(c.text) > 200
        ]
        if not candidates:
            continue
        chunk = rng.choice(candidates)
        value = _get_value(fp, spec)
        lex = lexical_supported(fp, value, [chunk.text])
        score = nli.entailment(chunk.text[:2000], claim) if nli is not None else None
        verdict = _verdict(lex, score)
        tested += 1
        if verdict == "SUPPORTED":
            false_positives += 1
            details.append(f"{fp} vs chunk {chunk.index}")

    return {
        "pairs_tested": tested,
        "false_positives": false_positives,
        "false_positive_rate": round(false_positives / tested, 4) if tested else None,
        "false_positive_detail": details,
    }


def verification_coverage(records: list[CitationRecord]) -> dict:
    """
    Proportion of attributed fields that are VERIFIABLE at all.

    A field is verifiable when a claim template exists for it, so the two
    verification tracks can express its assertion.  Fields with no template
    are reported UNSCORED — honest, but they contribute nothing to the
    evidence claim.  This metric separates "verified and supported" from
    "not verifiable in the first place", which are different results and
    should not be conflated when reporting attribution quality.
    """
    total = len(records)
    scored = [r for r in records if r.verdict not in ("UNSCORED",)]
    with_claim = [r for r in records if r.claim]
    return {
        "records_total": total,
        "records_with_claim_template": len(with_claim),
        "records_scored": len(scored),
        "verification_coverage": round(len(with_claim) / total, 4) if total else 0.0,
        "supported": sum(1 for r in records if r.verdict == "SUPPORTED"),
        "unsupported": sum(1 for r in records if r.verdict == "UNSUPPORTED"),
        "uncited": sum(1 for r in records if r.verdict == "UNCITED"),
        "unscored": sum(1 for r in records if r.verdict == "UNSCORED"),
    }


def make_calibration_sheet(
    records: list[CitationRecord],
    chunks: list[Chunk],
    out_path,
    include_verdicts: tuple[str, ...] = ("DISAGREE",),
) -> int:
    """
    Write the human adjudication sheet (markdown).  By default only
    DISAGREE items (the two verification tracks conflict) are included —
    agreement filtering per the calibration design.  Returns item count.
    """
    by_index = {c.index: c for c in chunks}
    items = [r for r in records if r.verdict in include_verdicts]
    lines = [
        "# Citation calibration sheet",
        "",
        "For each item: read the cited text and answer one question — does it",
        "state this value for this field?  Mark: SUPPORTED / NOT SUPPORTED / AMBIGUOUS.",
        "",
    ]
    for i, r in enumerate(items, 1):
        lines.append(f"---\n\n## Item {i} of {len(items)}")
        lines.append(f"**Field:** `{r.field_path}`  |  **Value:** `{r.value}`")
        lines.append(f"**Claim tested:** {r.claim}")
        lines.append(f"**Lexical:** {r.lexical_supported}  |  **NLI entailment:** "
                     f"{r.nli_entailment if r.nli_entailment is not None else 'n/a'}")
        for cid in r.reported_chunk_ids:
            if cid in by_index:
                lines.append(f"\n**Cited chunk {cid}:**\n> {by_index[cid].text[:900]}")
        lines.append("\n**Your verdict:** ______________________\n")
    out = "\n".join(lines) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(out)
    return len(items)
