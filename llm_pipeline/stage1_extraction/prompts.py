"""
prompts.py — Prompt construction (SCoT and focused re-extraction templates, context
assembly) and the Anthropic API interface.


References cited inside the prompt strings
------------------------------------------
Domain claims embedded in an extraction instruction are load-bearing: the model
is told to believe them, so a false one produces the same wrong extraction on
every run and neither the consensus vote nor the stability measurement can
detect it. Each is therefore attributed here in resolvable form. Instructions
that describe the SCHEMA rather than the domain carry no citation, and that
absence is the marker distinguishing the two.

  [Banz and Breen, 1986]
      Banz RW, Breen WJ. Sample-dependent results using accounting and market
      data: some evidence. Journal of Finance. 1986;41(4):779-93.
      Origin of look-ahead bias in the empirical asset-pricing literature:
      forming a portfolio on data not available at the formation date.
      Cited for: lag_months=0 being inadmissible.

  [Jegadeesh, 1990]
      Jegadeesh N. Evidence of predictable behavior of security returns.
      Journal of Finance. 1990;45(3):881-98.
      Documents significant negative first-order serial correlation in monthly
      returns, the short-term reversal the skip-month is designed to avoid.
      Cited for: the purpose of the skip month.

  [Jegadeesh and Titman, 1993]
      Jegadeesh N, Titman S. Returns to buying winners and selling losers:
      implications for stock market efficiency. Journal of Finance.
      1993;48(1):65-91.
      Source of the equity skip-month momentum convention.
      Cited for: the skip-month convention itself, and the warning NOT to
      transfer it to corporate bonds, where the microstructure effects
      motivating it are not established.

"""

from __future__ import annotations

import json
import os
import re
import textwrap
from typing import Callable, Optional

from llm_pipeline.stage1_extraction.schema import (
    StrategySpec,
)
from llm_pipeline.stage1_extraction.chunking import (
    Chunk,
)


MAX_CHUNK_CHARS = 2000  # truncate individual chunks to keep prompt manageable


def assemble_context(
    section_chunks: dict[str, list[Chunk]],
    caption_labels: dict[int, str] | None = None,
) -> str:
    """
    Format retrieved chunks into a labelled context block for the prompt.

    Each schema section gets its own sub-header so the LLM can
    cross-reference retrieval provenance during reasoning.

    caption_labels : optional mapping of chunk index → parent caption text.
        When provided, table body chunks are prefixed with a [Parent table: "..."]
        annotation so the LLM knows which named table they continue — critical for
        multi-chunk tables where the second chunk (e.g. the later rows of a large
        characteristic table) carries no table header in its own text.
    """
    if caption_labels is None:
        caption_labels = {}
    lines: list[str] = []
    for section_name, chunks in section_chunks.items():
        lines.append(f"\n### Retrieved passages — {section_name.replace('_', ' ').title()}\n")
        for c in chunks:
            # every chunk carries a stable identifier so the model can
            # report which chunk supported each committed value (chunk-ID
            # attribution). The identifier is the chunk's document index.
            prefix = f"[chunk {c.index:03d}] [{c.chunk_type.upper()}]"
            if c.section:
                prefix += f" §{c.section}"
            # Prepend parent caption text so the LLM can identify which named
            # table this chunk belongs to.  This is critical when a large table
            # is split across multiple Docling chunks: without this annotation,
            # the second chunk (e.g. items 16-29 of an appendix table) looks
            # like an anonymous list with no table header.
            if c.index in caption_labels:
                cap_preview = caption_labels[c.index][:120].replace('"', "'")
                prefix += f' [Parent table: "{cap_preview}"]'
            text = c.text[:MAX_CHUNK_CHARS]
            if len(c.text) > MAX_CHUNK_CHARS:
                text += " [...]"
            lines.append(f"{prefix}\n{text}\n")
    return "\n".join(lines)


SCOT_SYSTEM = textwrap.dedent("""\
    You are a specialist in quantitative finance and systematic trading strategies.
    Your task is to extract a precise, structured specification of a trading strategy
    from an academic paper, working only from the retrieved document passages provided.

    For each schema field you will:
    1. THINK — state what this field means computationally (what a quant needs to
       implement it), not just where it appears in the text.
    2. LOCATE — identify which retrieved passage(s) contain direct evidence.
    3. REASON — resolve any ambiguity; prefer exact numerical values over approximations.
    4. COMMIT — write the final extracted value.

    This reasoning discipline (Structured Chain-of-Thought) ensures every extracted
    value is grounded in its implementation role, not merely its textual position.
""")


SCOT_USER_TEMPLATE = textwrap.dedent("""\
    ## Source document
    {source_description}

    ## Retrieved document passages
    {context}

    ---

    ## Extraction task

    Extract the complete strategy specification into the JSON schema below.
    Work through each section in order, applying the THINK / LOCATE / REASON /
    COMMIT discipline described in your instructions.

    DOMAIN CLAIMS IN THESE INSTRUCTIONS CARRY CITATIONS. Where an instruction
    below asserts something about finance rather than about this schema, it
    names the source of that assertion in square brackets. An instruction with
    no citation is a statement about the SCHEMA, meaning what a field denotes
    here, not a claim about the literature. The distinction matters because a
    false domain claim in an extraction instruction produces the SAME wrong
    answer on every run, which no stability or consensus measurement detects.

    EQUATIONS ARE AUTHORITATIVE: where a quantity is defined by a displayed
    equation, the equation is the primary source and takes precedence over any
    prose paraphrase of it. Equations appear in the retrieved passages as LaTeX.
    Read them for: the variables entering a definition, constants and thresholds
    (a floor, cap, or fixed coefficient), and TIME SUBSCRIPTS, which specify when
    each quantity is measured relative to the return being modelled. Do not skip
    a passage because it is notation rather than prose.

    ### Schema (all fields)

    **document_metadata** (optional — extract if accessible from the document)
      title               : str?  — paper title verbatim as it appears on the document
      authors             : list  — author names in order of appearance
      year                : int?  — publication year as an integer
      doi                 : str?  — DOI string if present (without "doi:" prefix)

    **data_specification**
      data_source         : str?  — primary data source for bond prices/returns, named
                                    verbatim as the paper names it (a vendor, database, or
                                    index family). COMMIT null if no source is explicitly
                                    named. Do NOT speculate or guess a source name.
      country_filter      : str?  — country/domicile RESTRICTION applied to build the universe.
                                    Commit a value ONLY if the paper states a filtering
                                    operation on country or domicile (e.g. "we restrict the
                                    sample to issuers domiciled in X", "we exclude non-X
                                    issuers"). A descriptive mention of the market or of the
                                    data's nationality (e.g. naming a country's bond market,
                                    or using an index that happens to cover one country) is
                                    NOT a filter: commit null in that case. The universe's
                                    nationality is recorded via data_source, not here.
      date_range_start    : str?  — sample start month, format "YYYY-MM".
                                    CRITICAL: extract verbatim from the text only.
                                    Do NOT derive by arithmetic (e.g. subtracting a
                                    sample-length count from the end date). If the
                                    start month is not explicitly stated in the
                                    retrieved passages, COMMIT null — the agentic
                                    loop will retrieve the correct passage. A
                                    wrong confident value is worse than null.
      date_range_end      : str?  — sample end month, format "YYYY-MM".
                                    Extract verbatim; do NOT infer by arithmetic.
      universe_rules      : list  — ordered inclusion/exclusion filters.
      missing_data_policy : str?  — SHORT lowercase label for how missing characteristic
                                    observations are handled (median or mean imputation,
                                    forward fill, set to zero after standardisation,
                                    delete incomplete observations); null if not stated.

    UNIVERSE vs CHARACTERISTIC DISTINCTION (critical for universe_rules vs characteristics):
    A universe_rule is a binary inclusion/exclusion criterion applied to the bond universe
    (e.g. "OAS between X and Y bps" — keep or discard, no graded signal).
    A characteristic is a continuous or ordinal signal used as a cross-sectional predictor
    in the strategy (as a factor instrument, a sorting variable, a regressor, or a model
    feature, depending on the estimation technique).
    The two roles are INDEPENDENT, and one quantity may occupy both. A paper that keeps
    only bonds with OAS between X and Y bps AND uses the OAS level as a predictive signal
    has stated a universe rule and a characteristic; record BOTH. Recording only one loses
    information the backtest needs: without the rule the eligible set is wrong, without
    the characteristic the signal is absent.
    Classify by the OPERATION the paper describes, not by the variable:
      a binary keep/discard test against a threshold -> universe_rules
      a graded value entering a model, sort or regression -> characteristic
    **characteristic_specification**
      characteristics     : list of CharacteristicDef
        name              : str   — verbatim from paper
        representation    : str   — "continuous" | "ordinal" | "binary" | "constant"
                                    ("constant" = a column with the same value for every asset
                                    in every period, i.e. an intercept term)
        encoding_notes    : str?  — encoding detail when needed; use this field to record
                                    any resolved synonym (e.g. "also referred to as OAS")
        derived_from      : list? — component characteristics this one is BUILT FROM, when it
                                    is not a primitive signal. Populate for interactions
                                    (a characteristic formed as the product/cross of two
                                    others) and for transformations of another listed
                                    characteristic. Use the names of the component entries.
                                    Null for primitive characteristics measured directly.
        transformation    : str?  — SHORT lowercase label for a functional transform stated by
                                    the paper (e.g. a log, a rank, a change/difference, a
                                    winsorisation, an industry adjustment, an
                                    orthogonalisation); null if the raw quantity is used.
                                    This is the mathematical transform, NOT the
                                    cross-sectional standardisation (that is scale_type).
        formula           : str?  — the paper's own mathematical definition of the
                                    characteristic, COMPACT and in the paper's notation
                                    (copy the displayed equation or inline definition; LaTeX
                                    is fine). Populate when the definition states an
                                    operation the other fields cannot express — a ratio,
                                    difference, or product of quantities, or a definition
                                    that is not a simple transform of one input. Null if the
                                    paper gives no explicit definition. Do NOT paraphrase in
                                    prose and do NOT restate what transformation/lookback
                                    already capture.
                                    THE FORMULA MUST COME FROM A DEFINING SENTENCE OR
                                    EQUATION IN A RETRIEVED PASSAGE ("X is ...", "defined
                                    as ..."), never composed from the characteristic's NAME.
                                    A name like "Spread-to-D2D" suggests Spread/D2D, but the
                                    stated definition divides by a TRANSFORM of D2D; a name
                                    compresses the definition and committing the name's
                                    surface form is the same error as deriving a lag from a
                                    display name. No defining passage retrieved => null.
        scale             : str   — cross-sectional standardisation formula
        scale_type        : str?  — structured dispatch key; COMMIT for every characteristic:
                                    "rank_normalized_half" if rank/(N+1)-0.5 mapping to [-0.5,0.5];
                                    "z_score" if (x-mean)/std cross-sectionally;
                                    "none" for a constant term (fixed value, no standardisation);
                                    "other" ONLY if the SCHEME differs from every listed value.
                                    Any phrasing of cross-sectional rank scaling to [-0.5, 0.5]
                                    ("rank standardization", "rank/(N+1) - 0.5", "rank
                                    normalized") is the SAME scheme: commit
                                    "rank_normalized_half", never "other", for it. "other"
                                    describes an unlisted scheme, not uncertainty about
                                    phrasing; when committing "other", describe the scheme in
                                    scale and do not leave transformation null.
        lookback_months   : int?  — length in months of the historical window over which the
                                    characteristic is COMPUTED. Commit an integer only when the
                                    paper states a window LENGTH; commit null otherwise.
                                    CRITICAL DISTINCTION — window length vs data frequency:
                                      • A stated window LENGTH converts to months:
                                        "one-year change" = 12, "two-year window" = 24,
                                        "five-year change" = 60, "over the past N months" = N.
                                      • A statement of the input data's SAMPLING FREQUENCY or
                                        reporting frequency does NOT give a window length:
                                        "annual accounting data", "quarterly reported figures",
                                        "monthly returns" describe how often the underlying
                                        data arrive, not how much history is aggregated.
                                        If only the frequency is stated, commit null.
                                    A level or ratio read from a financial statement (leverage,
                                    profitability, book-to-price, debt ratios) is a point-in-time
                                    value with NO aggregation window: commit null, regardless of
                                    how often the statements are published.
                                    Do NOT infer a window from the reporting frequency of the
                                    data, from the characteristic's type, or from convention.
        lag_months        : int   — signal lag before the return period.
                                    If the paper explicitly states a lag or skip convention
                                    (e.g. "characteristics are lagged two months",
                                    "momentum measured from t-N to t-M, skipping the most
                                    recent month"), extract that exact value.
                                    NOTATION RULE (use before defaulting): if the paper states
                                    its model with explicit time subscripts, DERIVE the lag from
                                    the index difference between the return and the
                                    characteristics. E.g. a model in which returns indexed at
                                    t+1 are a function of characteristics indexed at t implies a
                                    one-period lag; convert periods to months using the data
                                    frequency (monthly data → 1 month). This is an EXTRACTED
                                    value, with the equation as its evidence — not a default.
                                    Only if the paper states neither a lag convention nor a
                                    time-indexed model: commit 1 as a SAFETY DEFAULT (a lag of 0
                                    would use information unavailable at the formation date,
                                    which is look-ahead bias [Banz and Breen,
                                    1986]) and record in encoding_notes
                                    that the lag was defaulted rather than stated, so the value
                                    is distinguishable from an extracted lag.
                                    Do not infer a lag convention from a different asset
                                    class (e.g. do not apply equity skip-month conventions
                                    [Jegadeesh and Titman, 1993] to bond
                                    characteristics unless explicitly stated: the
                                    microstructure effects motivating the equity
                                    convention are not established for corporate
                                    bonds).
                                    EXCEPTION 1: if the paper states a skip-month notation
                                    directly for a bond characteristic (e.g. "N-M momentum
                                    of bond returns" means the lookback window runs from
                                    t-N to t-M, so lag_months=M), extract that value. The
                                    restriction applies to importing conventions from equity
                                    research without explicit statement, not to notations
                                    the paper itself uses for bond signals.
                                    EXCEPTION 2: a constant term (fixed value of 1), if the
                                    model includes one, must have lag_months=0 — it is
                                    identical every period and lagging it is meaningless.
        confidence        : str   — COMMIT one of: "HIGH" (explicitly listed in a table or
                                    enumerated list in the retrieved text), "MEDIUM" (inferred
                                    from prose description or paraphrased), "LOW" (assumed from
                                    domain knowledge or absent from retrieved passages).
        evidence_snippet  : str?  — One verbatim sentence (≤ 30 words) from the retrieved text
                                    that directly supports this characteristic's inclusion. If no
                                    direct evidence exists in the retrieved passages, COMMIT null.

    DEDUPLICATION (apply before committing the characteristics list):
    Authors frequently use synonymous terms and acronyms interchangeably within the same paper.
    Before committing the characteristics list, identify and merge any entries that refer to the
    same financial concept under different names or abbreviations. Commit one canonical name per
    distinct concept. If you identify a synonym pair, keep the shorter or more common name as the
    canonical entry, record the alias in encoding_notes, and drop the duplicate entry entirely.
    Do not use string similarity — reason about financial meaning (e.g. "OAS" and "option-adjusted
    spread" are the same; "1-month momentum" and "12-month momentum" are distinct signals).
    CRITICAL: When uncertain whether two characteristics represent the same financial concept,
    include BOTH rather than suppressing one. It is easier to deduplicate in Stage 2 than to
    recover a missing characteristic. Only suppress a characteristic when you are confident it is
    an exact synonym for another already in the list. Example of a case where similar-sounding
    characteristics are DISTINCT and must both be included: bond return momentum (momentum of
    bond total returns) and credit spread momentum (momentum of the OAS level) are separate
    signals — do not merge them even if both use the same lookback window.
    SCOPE RESTRICTION: Only classify a variable as a characteristic if it is explicitly
    enumerated in the paper's specification of predictive characteristics (typically an
    appendix table or a numbered/bulleted list of characteristics). Do NOT include variables
    that are mentioned in passing in data description sections as available data fields unless
    they are separately confirmed in the characteristic specification. For example, if a data
    section states "our data include spread duration and option-adjusted spread as computed
    fields", these are data fields — only include them as characteristics if the characteristic
    list also names them.
    FULL CANDIDATE SET RULE (critical): The paper's numbered characteristic table defines the
    FULL characteristic set. Include EVERY numbered item from that table, including items that
    were not retained by any subsequent variable selection, screening, or shrinkage procedure
    described in the paper. Many papers report a "retained" or "selected" subset separately
    from the full candidate list; the retained subset is a proper subset of the full
    characteristic set, not a replacement for it. Variable selection results are NOT encoded
    in this IR — they are implemented in Stage 2. Do not use a "retained characteristics"
    prose list as your only source for items beyond the first page of a characteristic table.
    If a numbered item (e.g. a high-numbered row such as "24. ..." or "28. ...") appears in
    the table, it belongs in the characteristics list regardless of whether it appears
    elsewhere in the paper.

    **estimation_specification**
      model_type          : str   — SHORT model name or acronym exactly as the paper
                                    names it (a lowercase label or standard acronym, not a
                                    description; do not expand the acronym or add commentary)
      strategy_family     : str?  — dispatch category for the estimation technique; commit
                                    EXACTLY one of: "latent_factor" (returns modelled via
                                    latent/statistical factors whose loadings depend on
                                    characteristics), "characteristic_regression" (returns
                                    regressed directly on characteristics cross-sectionally),
                                    "cross_sectional_sort" (assets ranked on a signal into
                                    quantile portfolios, no fitted return model),
                                    "machine_learning" (returns predicted by a learned
                                    non-linear model over characteristics),
                                    "portfolio_optimisation" (weights from an explicit
                                    optimisation). Null if none applies. This classifies the
                                    technique; model_type keeps the paper's own name for it.
      n_factors_K         : int?  — number of latent or statistical factors, if the
                                    strategy uses a factor decomposition; null otherwise
      intercept           : bool? — whether an intercept / alpha term is included, only if
                                    the paper explicitly states this choice; null otherwise
      convergence_tol     : float?— convergence tolerance for an iterative estimation
                                    algorithm, if the paper states one
      max_iter            : int?  — maximum iterations for an iterative estimation
                                    algorithm, if the paper states one
      estimation_window   : str   — "expanding" | "rolling" | "full-sample"
      min_training_periods: int?  — training periods required before the first OOS prediction
      covariance_window_months: int? — window in months over which a covariance matrix or
                                    other second-moment input is estimated. Required for
                                    portfolio-optimisation strategies; null for techniques
                                    that estimate no second moments (sorts, single-name
                                    return regressions).
      hyperparameters     : obj?  — technique-specific estimation settings the fields above
                                    do not model, as key-value pairs: penalty strength and
                                    mixing ratio for penalised regression; tree count, depth,
                                    learning rate for ensembles; architecture and training
                                    settings for neural models. Portfolio sorts and ordinary
                                    least squares normally need none — commit null. If the
                                    paper reports a TUNING PROCEDURE (a search grid selected
                                    by cross-validation) rather than a fixed value, record
                                    the procedure as stated; do not invent a value.
      factor_mean_spec    : str?  — for latent-factor models only: a SHORT lowercase label
                                    for the factor-mean dynamic, if the paper states one;
                                    null otherwise. Do NOT assume a default.

    PRIMARY MODEL RULE (critical for estimation_specification): Academic papers introduce a
    primary proposed model and compare it against established baselines (typically simpler
    regression or factor-model benchmarks, or alternative estimation-window lengths). Extract
    estimation_specification parameters — including min_training_periods and
    estimation_window — exclusively for the authors' primary proposed model. Do NOT
    extract burn-in periods or rolling window lengths from comparison benchmark models;
    these are reported for contrast only and belong to a different specification.

    **return_construction_specification**
      return_type         : str   — SHORT lowercase snake_case label for the return
                                    definition (a label, not a description)
      scaling_method      : str?  — SHORT lowercase label for the return-scaling method;
                                    "none" if returns are unscaled
      scaling_window_months   : int? — window length in months over which the scaling
                                    quantity is estimated, when the scaling is
                                    backward-looking (e.g. a trailing volatility). Null
                                    when the scaling quantity is contemporaneous, or
                                    returns are unscaled.
      scaling_floor           : float?— floor applied to the scaling denominator, if one is stated
      hedging_approach    : str?  — SHORT lowercase label for the interest-rate hedge, if
                                    any; null if none
      prediction_horizon_months: int? — horizon in months of the return the model predicts
                                    (signal date to end of the modelled return). NOT the
                                    rebalancing frequency: a strategy may rebalance monthly
                                    while predicting a longer-horizon return with
                                    overlapping windows. Commit only if the paper states the
                                    horizon; null otherwise.

    **portfolio_construction_specification**
      formation_type      : str   — SHORT lowercase label for the portfolio-formation
                                    scheme named in the paper (a label, not a description)
      long_fraction       : float — top fraction held long
      short_fraction      : float?— bottom fraction held short; NULL for a long-only
                                    strategy with no short leg. Do not write 0.0 to mean
                                    "no short leg" — null distinguishes a long-only design
                                    from a long-short design with an empty short position.
      rebalancing_freq    : str   — e.g. "monthly"
      weighting           : str?  — "equal" | "value" | "signal" | null
      portfolio_constraints: list? — constraints applied when FORMING the portfolio, as
                                    SHORT lowercase labels; null if none stated.
                                    CRITICAL DISTINCTION from universe_rules: a universe
                                    rule filters which assets are ELIGIBLE before formation;
                                    a portfolio constraint shapes the RESULTING POSITIONS.
                                    Typical cases: neutralising the long-short spread along
                                    a risk dimension so that exposure does not drive the
                                    result, or limiting trading. Label form: describe the
                                    dimension plus the constraint, e.g. "<dimension>_neutral"
                                    or "turnover_limit". Extract only constraints the paper
                                    states; do not infer standard practice.

    FORMAT RULE for the enum-like fields above (model_type, factor_mean_spec, return_type,
    scaling_method, hedging_approach, formation_type, weighting): commit a SHORT canonical
    label — a single
    word or short snake_case token — NOT a full sentence, description, or formula. Normalise
    to lowercase snake_case (e.g. a two-word concept becomes "word_word"), so that the same
    concept yields the same token on every run. Preserve only a standard acronym's usual
    capitalisation. Record any supporting detail in extraction_notes, not in the field value
    itself.

    **evaluation_specification**
      oos_start_date      : str?  — start of the out-of-sample evaluation period as reported
                                    in the paper's principal performance table headers or
                                    footnotes, format "YYYY-MM".
                                    Example: if a table footnote says "the evaluation period
                                    is October 2007 to June 2018", return "2007-10".
                                    CRITICAL: do NOT derive this by arithmetic from the sample
                                    start date plus min_training_periods — that gives the first
                                    possible OOS prediction date, which is an estimation
                                    parameter, NOT the evaluation window. If the paper's
                                    performance tables do not state an explicit evaluation
                                    period start, leave null.
      oos_window_type     : str   — matching estimation_window
      performance_metrics : list  — objects {{"name": str, "metric_type": str?}} for every
                                    distinct evaluation metric the paper reports.
                                    name: SHORT snake_case label using the paper's own
                                      naming. NAMING RULE: when a metric is reported on an
                                      out-of-sample basis, prefix with "OOS_" so in-sample
                                      and out-of-sample variants remain distinguishable. If
                                      a paper reports several variants or decompositions of
                                      one metric, list each separately.
                                    metric_type: EXACTLY one of —
                                      "prediction_accuracy" (accuracy of forecast returns
                                        vs realisations: R-squared, RMSE, MAE, MSPE),
                                      "portfolio_performance" (performance of the traded
                                        strategy: Sharpe, information ratio, Sortino,
                                        maximum drawdown),
                                      "pricing" (ability to explain the cross-section:
                                        alpha, pricing errors),
                                      "signal_quality" (informativeness of the raw signal:
                                        information coefficient, rank IC, hit rate);
                                      null if none applies.
                                    Distinguish evaluation metrics from trading frictions
                                    (turnover, transaction costs). Do NOT include trading
                                    frictions here — they are implementation costs reported
                                    alongside performance tables, not evaluation metrics.
      transaction_cost_bps: float?— one-way cost in basis points
      benchmark           : str?  — R² denominator: "zero" | "mean" | other

    Additionally at root level:
      strategy_name       : str   — short human-readable name
      source_paper        : str   — full citation
      document_metadata   : obj?  — structured bibliographic metadata (title, authors, year, doi)
      extraction_notes    : str?  — ambiguities, assumptions, and UNREPRESENTABLE CONTENT.
                                    In particular: if the paper specifies an
                                    implementation detail that NO schema field can hold
                                    (a construction rule, an estimation step, a data
                                    treatment with no corresponding field), state it
                                    explicitly here rather than discarding it or forcing
                                    it into an unrelated field. Prefix such notes with
                                    "UNMAPPED:" so they can be found systematically.
                                    This distinguishes "the paper does not say it" from
                                    "the schema cannot record it" — the second is a
                                    schema gap, not an extraction failure.

    ---

    ## Output format

    First write your reasoning section by section using THINK / LOCATE /
    REASON / COMMIT for each field or logical group of fields. Then output
    the final JSON inside a ```json ... ``` code block. The JSON must be
    a single object matching the schema exactly, with ONE addition:

    a top-level key "citations" mapping field paths to the chunk identifiers
    (the [chunk NNN] labels on the retrieved passages) whose text directly
    supports the committed value. Rules for citations:
      - Cite the chunk(s) you actually read the value from — normally one,
        at most three.
      - Use dotted paths for scalar fields
        (e.g. "data_specification.date_range_start": [46])
        and bracketed paths for characteristic sub-fields
        (e.g. "characteristic[Bond volatility].lookback_months": [185]).
      - If you committed a value WITHOUT direct textual support (convention,
        inference), OMIT that field from citations entirely — do not cite a
        loosely related chunk. An honest omission is correct; a decorative
        citation is an error.
      - Null fields are never cited.

    Null fields should use JSON null, not the string "null".
    Lists that are empty should use [].
    Do not invent values not present in the passages; use null if genuinely absent.
""")


#: Signature of the language-model port.
#:
#: The pipeline touches the LLM in exactly one place (call_claude below).
#: Functions that need it accept a callable of this type with call_claude as the
#: default, rather than importing it directly, so an alternative implementation
#: (a stub in a test, a different provider) can be supplied without changing the
#: core.  Naming the type here keeps the contract in one place.
LLMCallable = Callable[..., str]


def call_claude(
    system: str,
    user: str,
    model: str = "claude-sonnet-4-6",
    max_tokens: int = 64000,   # model maximum; output scales with characteristic count
                               # (~30 characteristics ~12-15K tokens; 100+ char papers more)
                               # max_tokens is a ceiling not a target — no cost if output shorter
    usage_accumulator: Optional[list] = None,
) -> str:
    """
    Call the Anthropic API and return the text content of the response.

    The ANTHROPIC_API_KEY environment variable must be set.

    Parameters
    ----------
    usage_accumulator : Optional[list]
        If provided, a dict of {input_tokens, output_tokens} is appended after
        each call.  Callers sum these to get total token usage for run_metadata.
    """
    try:
        import anthropic
    except ImportError:
        raise ImportError(
            "anthropic SDK not installed. Install with: pip install anthropic"
        )

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable not set. "
            "Export it before running:\n"
            "    export ANTHROPIC_API_KEY=sk-ant-..."
        )

    # max_retries=3: SDK-level exponential backoff for transient 429/5xx errors.
    client = anthropic.Anthropic(api_key=api_key, max_retries=3)

    # Streaming is required for large max_tokens values: the SDK raises ValueError
    # for non-streaming calls it estimates will exceed 10 minutes (based on max_tokens).
    # For papers with many characteristics, the SCoT reasoning + JSON output can
    # reach 30K+ tokens; streaming removes the timeout constraint entirely.
    # get_final_message waits for completion and returns the full Message object
    # (including .usage), while still benefiting from streaming's timeout removal.
    with client.messages.stream(
        model=model,
        max_tokens=max_tokens,
        temperature=0,   # deterministic extraction; stochasticity comes from
                         # retrieval diversity (multi-query), not generation noise.
        system=system,
        messages=[{"role": "user", "content": user}],
    ) as stream:
        message = stream.get_final_message()

    if usage_accumulator is not None:
        usage_accumulator.append({
            "input_tokens": message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens,
        })

    # The response is a list of typed blocks, only some of which carry text
    # (thinking blocks, tool-use blocks and tool results do not).  Indexing
    # position zero assumes the first block is a text block, which raises
    # AttributeError whenever it is not.  Take the first block that has text.
    for block in message.content:
        text = getattr(block, "text", None)
        if text is not None:
            return text
    raise ValueError(
        "Model response contained no text block; got block types: "
        + ", ".join(type(b).__name__ for b in message.content)
    )


def extract_json_block(llm_response: str) -> dict:
    """
    Extract the JSON object from a ```json ... ``` fenced code block.

    Raises ValueError if no valid JSON block is found.
    """
    pattern = r"```json\s*([\s\S]*?)```"
    match = re.search(pattern, llm_response)
    if not match:
        # Try without the language tag
        pattern_bare = r"```\s*(\{[\s\S]*?\})\s*```"
        match = re.search(pattern_bare, llm_response)
    if not match:
        raise ValueError(
            "No ```json ... ``` block found in LLM response. "
            "Full response saved to results/stage1/llm_raw_response.txt for inspection."
        )
    raw = match.group(1).strip()
    return json.loads(raw)


FOCUSED_SYSTEM = textwrap.dedent("""\
    You are a specialist in quantitative finance strategy extraction.
    A prior extraction pass produced a strategy specification that may have
    missing or incorrect values for specific fields.
    Your task is to re-evaluate ONLY those listed fields using the retrieved passages.

    For each field:
    1. LOCATE — find the relevant passage containing direct evidence.
    2. REASON — confirm the value belongs to the primary model, not a comparison benchmark.
    3. COMMIT — if the retrieved evidence supports the current value, retain it.
               If evidence contradicts it or no evidence exists, replace it or set null.

    Do not re-extract or modify any field not listed for re-evaluation.
""")


def build_focused_prompt(
    missing_fields: list[str],
    targeted_context: str,
    spec: "StrategySpec",
) -> str:
    """
    Build the focused re-extraction user prompt for a specific set of missing fields.

    Constructs a field description list and a skeleton JSON output format
    that the LLM fills in. Only fields present in missing_fields are included
    in the output schema, ensuring the LLM does not touch other spec values.
    """
    field_lines: list[str] = []
    output_keys: list[str] = []

    SCALAR_DESCRIPTIONS: dict[str, str] = {
        "oos_start_date": (
            'oos_start_date (str, format "YYYY-MM"): start of the OOS evaluation period '
            'as stated in the paper\'s principal performance table header or footnote '
            '(e.g. "October 2007 to June 2018" → "2007-10"). '
            'Do NOT compute from sample start + min_training_periods; '
            'that is the estimation burn-in period, not the evaluation window. '
            'Commit null if no explicit evaluation period start is stated in the tables.'
        ),
        "hyperparameters": (
            "hyperparameters (object): technique-specific estimation settings as key-value "
            "pairs (penalty strength, tree count, depth, learning rate, architecture, "
            "training settings). If the paper reports a tuning procedure (a search grid "
            "selected by cross-validation) rather than fixed values, record the procedure "
            "as stated. Commit null if the paper states no such settings."
        ),
        "min_training_periods": (
            "min_training_periods (int): minimum training months before first OOS prediction. "
            "Look for a stated burn-in period or minimum initial window for the primary model."
        ),
        "scaling_floor": (
            "scaling_floor (float): denominator floor for the return scaling factor. "
            "Look for a stated floor, minimum, or 'set at' value for the scaling denominator."
        ),
        "weighting": (
            'weighting (str: "equal" | "value" | "signal"): within-leg weighting scheme in the '
            "long-short portfolio. Look for how bonds are weighted within each sorted group."
        ),
        "data_source": (
            "data_source (str): primary data source for bond prices/returns, verbatim from "
            "the paper. Look for a named vendor, database, or index family; null if none."
        ),
        "date_range_start": (
            'date_range_start (str, format "YYYY-MM"): sample start date. '
            "Look for 'sample period begins', 'data from', 'starting [month year]'."
        ),
        "factor_mean_spec": (
            "factor_mean_spec (str): SHORT lowercase label for how the paper "
            "estimates expected factor returns (the factor-mean dynamic), e.g. "
            "an average of realised factor returns over the training window. "
            "Extract only if the paper states the estimator; commit null "
            "otherwise. Do not assume a default specification."
        ),
        "signal_definition": (
            "signal_definition (str): the per-asset ranking signal the sort is "
            "performed on, compact, in the paper's own notation (for example a "
            "model-predicted expected return built from estimated loadings and "
            "factor means). Extract only from a stated definition; commit null "
            "if the paper does not state the sort variable explicitly."
        ),
    }

    for field in missing_fields:
        if field in SCALAR_DESCRIPTIONS:
            field_lines.append(f"- {SCALAR_DESCRIPTIONS[field]}")
            output_keys.append(f'  "{field}": null')

    # Characteristic-level fields
    chars = spec.characteristic_specification.characteristics
    char_targets: dict[str, list[str]] = {}  # char name → list of sub-fields to fill

    if "lag_months" in missing_fields:
        for c in chars:
            if any(kw in c.name.lower() for kw in ("mom", "momentum")) and c.lag_months in (None, 0, 1):
                char_targets.setdefault(c.name, []).append("lag_months")
        if char_targets:
            names_preview = ", ".join(list(char_targets.keys())[:5])
            field_lines.append(
                "- lag_months (int): explicit lag convention for momentum characteristics. "
                "Apply these in order; the first that applies wins:\n"
                "  (0) STATED NOTATION TAKES PRECEDENCE: if the paper writes the signal with "
                "      explicit time subscripts, DERIVE the lag from the index difference "
                "      between the return and the characteristic. A derived lag is an "
                "      EXTRACTED value and overrides both conventions below.\n"
                "      NOTATION MUST COME FROM PASSAGE TEXT, NOT FROM THE NAME: a "
                "      characteristic NAME such as 'Mom. 6m' or '6-month momentum' states "
                "      the WINDOW LENGTH only; it is not time-subscript notation and says "
                "      nothing about the lag. Deriving a lag from the display name, or "
                "      setting lag equal to the lookback window, is the window/lag "
                "      conflation error. Apply rule (0) only when a retrieved passage "
                "      shows the subscripts.\n"
                "  (A) RETURN MOMENTUM (e.g. 'N-M momentum of bond/stock returns'): "
                "      lag = M (the second number in the notation). "
                "      The skip-month M avoids short-term return reversal\n"
                "      [Jegadeesh and Titman, 1993; Jegadeesh, 1990].\n"
                "  (B) LEVEL-CHANGE MOMENTUM (e.g. 'log of spread X months earlier minus "
                "      current log spread', 'X-month change in spread/price'), where the "
                "      paper states NO subscripts and NO lag: "
                "      commit lag = 1. Level-change signals do not use the return skip "
                "      convention, and the most recently available value is one month old. "
                "      This is a DEFAULT, not a reading of the paper: record in "
                "      encoding_notes that it was defaulted. "
                "      Do NOT apply the N-M return momentum convention to level-change signals.\n"
                "  If NO explicit lag or skip convention is stated for a characteristic: "
                "      commit lag_months=1 as a safety default and note in encoding_notes "
                "      that it was defaulted. Do NOT assert a skip-month convention (e.g. "
                "      lag=2) that the paper does not state — the skip convention is a "
                "      modelling choice papers make explicitly, not a universal default. "
                "  lag_months=0 is NEVER correct for any momentum characteristic — "
                "  it would use information unavailable at the formation date, "
                "  which is look-ahead bias [Banz and Breen, 1986]. "
                f"Targets: {names_preview}."
            )

    if "characteristic_lookback_months" in missing_fields:
        for c in chars:
            if c.lookback_months is None and c.lag_months != 0:
                char_targets.setdefault(c.name, []).append("lookback_months")
        lookback_targets = [n for n, fs in char_targets.items() if "lookback_months" in fs]
        if lookback_targets:
            names_preview = ", ".join(lookback_targets[:8])
            field_lines.append(
                "- lookback_months (int): length in months of the window over which the "
                "characteristic is COMPUTED. Look for any explicit statement of the "
                "computation window, in any phrasing — e.g. 'past N months', 'over the "
                "previous N months', 'trailing N months', 'over the last year', "
                "'a five-year change', 'estimated over a 60-month window', 'rolling "
                "five-year window', 'using N years of history'. Convert years to months. "
                "Commit a value ONLY where the paper states a window LENGTH; a statement of "
                "the data's reporting frequency ('annual accounting data', 'quarterly "
                "figures') is NOT a window — leave those null. "
                f"Targets: {names_preview}."
            )

    # Build the JSON skeleton for characteristic fields
    char_entries: list[str] = []
    for char_name, sub_fields in char_targets.items():
        parts = [f'"name": "{char_name}"']
        for sf in sub_fields:
            parts.append(f'"{sf}": null')
        char_entries.append("    {" + ", ".join(parts) + "}")

    if char_entries:
        char_json = '  "characteristics": [\n' + ",\n".join(char_entries) + "\n  ]"
        output_keys.append(char_json)

    partial_json = "{\n" + ",\n".join(output_keys) + "\n}"

    return textwrap.dedent(f"""\
## Missing fields to extract
{chr(10).join(field_lines)}

## Retrieved passages (targeted for the above fields)
{targeted_context}

---

## Instructions
Apply LOCATE / REASON / COMMIT for each missing field.
PRIMARY MODEL RULE: extract values for the primary proposed model only,
not for comparison benchmarks or alternative specifications.
If no direct evidence exists in the passages for a field, leave it as null.

## Output
Return ONLY a JSON object with the following structure (no prose, no preamble):

```json
{partial_json}
```

Fill null values where evidence is found. Do not add or remove keys, with ONE
exception: add a top-level "citations" key mapping each field you filled to
the chunk identifiers (the [chunk NNN] labels above) whose text directly
supports the value — e.g. "citations": {{"data_specification.date_range_start": [46]}}.
Omit fields you filled by convention or inference rather than direct textual
support; never cite a loosely related chunk.
""")
