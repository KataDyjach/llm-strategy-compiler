"""
queries.py — retrieval query vocabulary and field registries for Stage 1.

Contains only data: no functions, no side effects, no imports beyond typing.

Design rule: all queries use generic domain vocabulary — no
paper-specific terms, model names, parameter values, or notation from a
particular paper — so the retrieval layer functions correctly for any
quantitative finance strategy paper, not only the primary evaluation target.

Characterised design decisions, recorded so they are not revisited without
new evidence:

  Figure CONTENT is out of scope.  Figure captions are parsed as ordinary
  chunks and are reachable through the text path (see the workflow variant in
  the estimation section).  Reading the figure image would require vision
  processing, and in this literature the extractable specification — window
  lengths, hyperparameter values, cost assumptions — is stated in text,
  tables, or equations, because readers need to reproduce it.  A diagram is
  therefore rarely the sole source of any field the schema stores.

  Footnote demotion is scoped to scalar metadata fields, NOT generalised by
  extraction policy.  Its justification is specific: for sample dates and
  scalar parameters, body prose is authoritative and footnotes are secondary
  mentions.  That does not hold for characteristic definitions and window
  lengths, which frequently live in appendices and footnote-adjacent text, so
  applying the demotion by policy would extend a rule beyond its evidence and
  degrade retrieval for the fields that have been hardest to recover.

  Queries are hand-written rather than generated from schema field
  descriptions.  They encode how PAPERS PHRASE things, which the schema does
  not contain: "study period observation period time period covered" is not
  derivable from "first month of the primary dataset".  Generated queries
  would restate field definitions, which is the formulation that already
  fails to retrieve.
"""

# ---------------------------------------------------------------------------
# Section-level multi-query retrieval vocabulary
#
# Queries are intentionally diverse so retrieval covers different vocabulary
# and notation styles; pooled results are deduplicated before injection.
# ---------------------------------------------------------------------------

SECTION_QUERIES: dict[str, list[str]] = {
    "data_specification": [
        # Q1 — domain terminology
        "corporate bond transaction data universe construction sample period filtering",
        # Q2 — positional language
        "data section describes bond universe inclusion exclusion criteria date range country",
        # Q3 — mathematical / structural notation
        "sample period T observations bond panel N cross-section universe filter selection",
        # Q4 — universe construction / sample selection filters
        # Targets paragraphs that enumerate bond-level exclusion rules (minimum maturity,
        # price bounds, outstanding amount, rating requirements, domicile) — these are
        # often reported separately from the main data description in a "sample construction"
        # or "variable definitions" paragraph and are missed by Q1–Q3.
        "sample construction bond exclusion inclusion rules minimum maturity price outstanding rating filter",
    ],
    "characteristic_specification": [
        # Q1 — domain terminology
        "bond characteristics signals instruments factor loadings cross-sectional appendix table",
        # Q2 — positional language
        "appendix table lists all characteristics used as instruments in the factor model",
        # Q3 — mathematical / structural notation
        "characteristic set predictive signals standardisation rank scaling lookback window lag",
        # Q4 — appendix-specific: targets maturity, coupon, price and other appendix-only chars
        "maturity coupon price rating bond characteristics appendix complete list all variables",
        # Q5 — completeness targeting: retrieves the second half of large characteristic tables
        # Papers with 20+ characteristics split the characteristic table across multiple Docling chunks;
        # Q1–Q4 may surface only the first chunk (items 1–14). This query explicitly targets
        # "complete list" / "all ... including" language that appears in later rows or in a
        # prose summary that enumerates the full set. Generalisable to any factor paper.
        "complete list all instruments characteristics including remaining full enumeration appendix numbered",
        # Q6 — notation-aware: some characteristics are defined only by a
        # displayed equation (a ratio, a beta from a stated regression, a
        # moment computed over a window) and never described in prose.
        "characteristic defined equation formula computed as ratio coefficient regression estimated",
    ],
    "estimation_specification": [
        # Q1 — domain terminology (kept factor-oriented; Q6/Q7 below cover
        # non-factor estimation so this variant is not the only entry point)
        "model estimation procedure number of factors convergence criterion latent factor",
        # Q2 — positional language
        "estimation section describes model type factor dimensionality convergence iterations",
        # Q3 — mathematical / structural notation
        "K latent factors loading matrix estimation tolerance max iterations factor decomposition",
        # Q4 — OOS start date: targets "out-of-sample period begins" / comparison window start
        "out-of-sample period begins evaluation starts expanding window OOS start date year month",
        # Q5 — notation-aware: many papers state the model only as an equation.
        # Formula enrichment stores equations as LaTeX, so this variant targets
        # the notation in which the specification is actually defined.
        "model equation specification returns time subscript index estimated parameters notation",
        # Q6 — non-latent estimation: Q1/Q3 use latent-factor vocabulary, which
        # does not match papers estimating by cross-sectional regression,
        # portfolio sorting, or machine learning. Separate variant rather than
        # extra terms in Q1, since BM25 scores by term overlap and longer
        # queries dilute the signal.
        "cross-sectional regression predictive model fitted estimated coefficients training procedure",
        # Q7 — objective and optimisation vocabulary, for papers that define the
        # estimation through a loss or objective function rather than prose.
        "objective function loss minimised penalty regularisation optimisation estimator solved",
        # Q8 — methodology figures: papers (especially machine-learning ones)
        # summarise the training/prediction/portfolio workflow in a diagram.
        # Figure captions are parsed as ordinary chunks, so this variant reaches
        # them and their surrounding prose through the text path; the figure
        # IMAGE is not read (that would require vision processing, which is
        # deliberately out of scope — see the design note in the module docstring).
        "figure illustrates workflow diagram overview procedure steps training prediction pipeline",
    ],
    "return_construction_specification": [
        # Q1 — domain terminology
        "return construction credit excess return scaling normalisation hedging adjustment floor",
        # Q2 — positional language
        "return section describes how bond returns are computed scaled adjusted hedged",
        # Q3 — mathematical / structural notation
        "excess return scaling denominator floor normalisation duration hedge risk-free rate",
        # Q4 — denominator floor / cap: targets any max(x, threshold) or min(x, cap) pattern
        # in return normalisation. Generalisable to any paper that floors or caps a scaling
        # denominator (e.g. DtS floor, volatility floor, duration cap).
        "denominator floor cap threshold maximum minimum scaling factor return normalisation value",
        # Q5 — notation-aware: return definitions (excess return, scaling,
        # hedging) are frequently given only as a displayed equation.
        "return equation formula defined as numerator denominator subscript notation scaled",
        # Q6 — prediction target: papers often distinguish the signal from the
        # quantity being modelled (the dependent variable / forward return),
        # which is what return_type records.
        "holding period return realised forward return dependent variable predicted target horizon",
    ],
    "portfolio_construction_specification": [
        # Q1 — domain terminology
        "long short portfolio formation sorting rebalancing transaction cost weighting scheme",
        # Q2 — positional language
        "portfolio section describes sorting rules long short construction rebalancing frequency",
        # Q3 — mathematical / structural notation
        "top bottom fraction quantile sort spread portfolio equal value weighting rebalancing",
        # Q4 — within-leg weighting scheme
        # Papers often state "equal-weighted within each quintile" or "value-weighted"
        # in a sentence separate from the sorting description; Q1–Q3 retrieve the sorting
        # mechanics but not necessarily the within-leg weighting detail.
        "equal weighted value signal weighted within portfolio leg quintile decile construction",
        # Q5 — formation constraints: neutralisation along a risk dimension and
        # trading limits are common in bond factor research (credit exposure
        # otherwise dominates the long-short spread) and are stated separately
        # from the sorting mechanics.
        "neutral neutralised matched exposure constraint hedged sector rating duration turnover limit",
    ],
    "evaluation_specification": [
        # Q1 — domain terminology
        "out of sample performance evaluation metrics Sharpe ratio expanding window benchmark",
        # Q2 — positional language
        "evaluation section describes performance metrics benchmark transaction cost net gross",
        # Q3 — mathematical / structural notation
        "OOS R squared benchmark zero mean Sharpe ratio annualised performance metric tolerance",
        # Q4 — risk-adjusted and pricing metrics beyond Sharpe/R2: papers report
        # varied metric sets, and Q1-Q3 under-retrieve alpha and significance
        # testing.
        "alpha information ratio t-statistic significance pricing error abnormal return",
        # Q5 — risk and implementation reporting (drawdown, turnover, capacity).
        # Retrieved so the model can see them; the prompt decides whether each is
        # an evaluation metric or a trading friction.
        "maximum drawdown volatility turnover capacity hit rate information coefficient reported",
    ],
}


# ---------------------------------------------------------------------------
# Lookback-window requirement keywords
#
# Keywords that identify characteristics requiring a historical lookback window.
# Used by check_coverage and the BM25 lookback supplement to distinguish
# 'contemporaneous by design' (null lookback is correct) from 'window-based
# but lookback not yet extracted' (null lookback is a gap).
# Kept generic — these terms appear in factor papers across asset classes.
# ---------------------------------------------------------------------------

_LOOKBACK_REQUIRED_KEYWORDS: frozenset[str] = frozenset({
    "mom", "momentum",       # momentum signals (any horizon)
    "volatility",            # realised/rolling volatility
    "skewness", "skew",      # higher-moment risk measures
    "kurtosis",              # higher-moment risk measures
    "value-at-risk",         # tail-risk measures
    "beta",                  # market/factor betas estimated over a window
    "change",                # rate-of-change / difference signals
    "turnover",              # sales turnover measured over a window
    # Window-implying words that appear in characteristic NAMES (as opposed to
    # in body prose, which the retrieval queries cover separately).
    "realised", "realized",  # e.g. "Realised volatility"
    "cumulative",            # e.g. "Cumulative excess return"
    "trailing", "rolling",   # e.g. "Trailing 12-month profitability"
    "drawdown",              # computed over a historical window
    "correlation",           # estimated over a window
    # Further window-implying signal families common in the cross-sectional
    # literature.  Deliberately excluded: bare "vol" (substring-matches
    # "volume", often point-in-time) and "average" (matches "average rating",
    # contemporaneous) — both would trigger repair on fields that are correctly
    # null.
    "reversal",              # short-term reversal is window-defined
    "trend",                 # trend signals aggregate over a window
    "growth",                # asset/sales growth: a change over a period
    "dispersion",            # dispersion measures aggregate over a window
    "downside",              # downside deviation / semivariance
    "idiosyncratic",         # residual volatility from a factor regression
    "residual",              # residual momentum / residual volatility
    "illiquidity",           # e.g. Amihud measure, computed over a window
    "tail",                  # tail-risk measures
    "persistence",           # autocorrelation-based measures
    "autocorrelation",
})


# ---------------------------------------------------------------------------
# Agentic RAG: targeted fallback queries per field name.
#
# When check_coverage identifies a field as null or low-confidence, the
# corresponding queries are used for a second-pass retrieval targeting only
# that field. Queries are generic (no paper-specific terms) so the fallback
# loop generalises to strategy papers beyond the primary evaluation target.
# ---------------------------------------------------------------------------

FIELD_FALLBACK_QUERIES: dict[str, list[str]] = {
    "oos_start_date": [
        "out-of-sample period begins first OOS month year date evaluation starts",
        "OOS evaluation window begins first prediction date year comparison",
        "out-of-sample period comparison window start date first month year",
    ],
    "hyperparameters": [
        "hyperparameters tuned selected cross-validation grid search values chosen",
        "penalty parameter regularisation strength number of trees depth learning rate",
        "training configuration settings validation sample tuning procedure specified",
    ],
    "min_training_periods": [
        "minimum training periods burn-in months before first out-of-sample prediction",
        "expanding window minimum observations initial estimation window length",
        "initial in-sample period minimum observations before forecasting begins",
    ],
    # Dimensionality of a factor decomposition.  Chased only for strategy
    # families that HAVE a factor count (see check_coverage), since regressions
    # and portfolio sorts legitimately have none.  Phrased around how papers
    # state the quantity (a chosen number, a reported specification, a
    # selection criterion) rather than around the schema field name.
    "n_factors_K": [
        "number of factors K chosen specification latent factors used model",
        "we use K factors dimension of the factor structure number selected",
        "factor selection criterion how many factors reported specification",
    ],
    "scaling_floor": [
        "DtS floor minimum denominator scaling bond return normalisation floor value",
        "duration times spread denominator floor scaling factor return set at",
        "return scaling denominator minimum floor threshold value set at",
    ],
    "weighting": [
        "equal weighted within portfolio quintile long short leg construction",
        "portfolio weighting equal value signal weighted within each sorted group",
        "bonds equal weighted within long short portfolio construction",
    ],
    "data_source": [
        "transaction data source vendor database bond trade data provider name",
        "bond transaction data obtained from vendor source name database",
        "data from source corporate bond transaction vendor provider name",
    ],
    # Factor-mean dynamic: how the paper estimates expected factor
    # returns. Phrasing-neutral shapes of how any conditional factor paper
    # states it (an average, a prevailing mean, a modelled dynamic).
    "factor_mean_spec": [
        "expected factor returns estimated average factor return constant mean",
        "factor risk premia estimated historical average mean up to time t",
        "expected returns lambda estimate prevailing sample mean of factors",
    ],
    # Ranking signal: the per-asset quantity the sort is performed on.
    "signal_definition": [
        "bonds sorted ranked on model expected return predicted signal",
        "sort variable ranking signal expected excess return form portfolios",
        "portfolios formed on predicted expected returns rank assets each month",
    ],
    "date_range_start": [
        "sample period starts begins from date year month data coverage start",
        "sample beginning first year month data available start period",
        "data sample start date first observation year bond panel",
        # phrasing-neutral metadata vocabulary — generic across empirical
        # papers; deliberately avoids any single paper's verbatim phrasing.
        "study period observation period time period covered analysis spans",
        "dataset begins ends coverage earliest month year data span",
    ],
    # queries for the remaining scalar metadata fields, used by the
    # unconditional evidence sweep (and available to the agentic loop).
    "date_range_end": [
        "sample period ends through until last final month year data coverage",
        "dataset ends final month year end of sample observation period",
        "study period spans through concluding month year",
    ],
    "transaction_cost_bps": [
        "transaction cost basis points bps one-way round-trip assumption",
        "net returns after transaction costs trading cost estimate bps",
        "turnover trading costs basis points net Sharpe ratio",
    ],
    "lag_months": [
        "signal lag months skip convention momentum characteristics lagged before return",
        "momentum lookback skip month convention characteristics measured signal timing",
        "N-M skip month lag convention momentum characteristics measured signal timing lag",
        # Notation-aware variants: most quantitative papers specify signal timing
        # through the time subscripts of the model equation (characteristics
        # indexed at t predicting returns at t+1) rather than in prose.  Formula
        # enrichment stores equations as LaTeX, so these queries target that
        # notation to surface the model specification for the lag field.
        "model equation time subscript characteristics t returns t+1 predictive regression",
        "specification returns regressed on lagged characteristics time index period",
        # Information-timing phrasing: many papers never use the word "lag" and
        # instead describe what is known or available at portfolio formation.
        "information available known at time of formation observable prior to holding period",
    ],
    "characteristic_lookback_months": [
        "lookback window months bond characteristics volatility skewness past periods",
        "bond return skewness past months lookback window volatility VaR periods",
        "characteristic window past months lookback periods bond credit signal length",
        # Generic temporal-window phrasing: papers frequently state a window as
        # "rolling", "trailing", or "formation period" without the word lookback.
        "rolling trailing moving window historical estimation formation period computed over",
        "measurement window backward-looking using history of preceding N months prior period",
    ],
}


# ---------------------------------------------------------------------------
# Scalar metadata field registry
#
# Scalar metadata fields where body prose outranks footnotes as the
# authoritative source.  When any of these appear in the agentic fallback
# target list, retrieval applies a footnote demotion weight.  The same
# registry drives the unconditional evidence sweep.
# ---------------------------------------------------------------------------

_SCALAR_METADATA_FIELDS: frozenset[str] = frozenset({
    "date_range_start",
    "date_range_end",
    "oos_start_date",
    "min_training_periods",
    "scaling_floor",
    "transaction_cost_bps",
})

# Multiplicative weight applied to footnote chunk RRF scores when retrieving
# for scalar metadata fields.  0.5 halves the footnote score, so a body prose
# chunk with two-thirds the raw RRF score will outrank it.
_FOOTNOTE_WEIGHT_SCALAR = 0.5
