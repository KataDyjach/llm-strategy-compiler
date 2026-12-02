"""
Behavioural tests for evidence attribution.

Covers:
  - _value_match_variants / _determine_was_cited: citation matching via
    normalised value variants (ISO dates, snake_case, numeric+unit).
  - _months_was_cited: sub-field citations require an explicit window
    statement; no parent-snippet inheritance (no evidence laundering).
  - ProvenanceTracker.record_evidence_chunks: evidence sweep must not
    mark fields as agentic-targeted (no NOT_STATED -> NOT_FOUND flips).
  - run_evidence_sweep: execution test — every scalar metadata field is
    visited, retrieval executes, chunks are merged into the evidence set.
"""

import warnings

warnings.filterwarnings("ignore")


from llm_pipeline.stage1_extraction.extract import (
    _SCALAR_METADATA_FIELDS,
    FIELD_FALLBACK_QUERIES,
    Chunk,
    ProvenanceTracker,
    _determine_was_cited,
    _months_value_variants,
    _months_was_cited,
    _value_match_variants,
    build_bm25_index,
    run_evidence_sweep,
)


def mk(text: str, index: int = 0) -> Chunk:
    return Chunk(text=text, section="", chunk_type="text", index=index)


# ---------------------------------------------------------------------------
# citation-value normalisation
# ---------------------------------------------------------------------------

class TestValueMatchVariants:
    def test_iso_date_matches_prose_full_month(self):
        assert _determine_was_cited(
            mk("The sample is January 1999 through December 2020."), "1999-01", None
        )

    def test_iso_date_matches_prose_of_form(self):
        assert _determine_was_cited(
            mk("Our main data set starts in December of 1999."), "1999-12", None
        )

    def test_iso_date_matches_abbreviated_month(self):
        assert _determine_was_cited(mk("begins Dec. 1999"), "1999-12", None)

    def test_iso_date_no_false_positive(self):
        assert not _determine_was_cited(
            mk("The sample is January 1999."), "1999-12", None
        )

    def test_numeric_bps(self):
        assert _determine_was_cited(mk("one-way cost of 19 bps"), 19.0, None)
        assert _determine_was_cited(mk("we assume 19 basis points"), 19.0, None)
        assert not _determine_was_cited(mk("we assume 25 bps"), 19.0, None)

    def test_snake_case(self):
        assert _determine_was_cited(
            mk("we use the credit excess return"), "credit_excess", None
        )

    def test_booleans_never_string_matched(self):
        assert not _determine_was_cited(mk("false discovery rate"), False, None)
        assert _value_match_variants(True) == []
        assert _value_match_variants(False) == []

    def test_bare_small_int_unattributable(self):
        # Documented limitation: K=5 cannot be attributed by string matching.
        assert not _determine_was_cited(mk("benchmark five-factor model"), 5, None)


# ---------------------------------------------------------------------------
# explicit window statements for month sub-fields (no evidence laundering)
# ---------------------------------------------------------------------------

class TestMonthsWasCited:
    def test_numeric_month_forms_cite(self):
        assert _months_was_cited(mk("volatility over the trailing 24-month window"), 24)
        assert _months_was_cited(mk("computed over 36 months of returns"), 36)

    def test_word_number_forms_cite(self):
        assert _months_was_cited(mk("six-month momentum of bond returns"), 6)
        assert _months_was_cited(mk("lagged by one month"), 1)

    def test_year_equivalents_cite(self):
        assert _months_was_cited(mk("the five-year change in profitability"), 60)
        assert _months_was_cited(mk("a 2-year rolling window"), 24)

    def test_name_row_does_not_cite(self):
        # The laundering case: a table name-row supports the characteristic's
        # existence, not its lookback value.
        assert not _months_was_cited(
            mk("15. Book leverage-Asness, Frazzini, and Pedersen (2019)"), 12
        )

    def test_frequency_adjectives_do_not_cite(self):
        # Policy: frequency describes reporting cadence, not window length.
        # Accepting annual->12 would legitimise type-based inference.
        assert not _months_was_cited(mk("based on annual accounting data"), 12)
        assert not _months_was_cited(mk("quarterly standard deviation of sales"), 3)

    def test_no_cross_value_match(self):
        assert not _months_was_cited(mk("a 36-month trailing window"), 24)

    def test_none_never_cited(self):
        assert not _months_was_cited(mk("any text at all"), None)

    def test_variants_shapes(self):
        v = _months_value_variants(60)
        assert "60-month" in v and "five-year" in v and "5-year" in v
        v1 = _months_value_variants(6)
        assert "six-month" in v1 and "6 months" in v1


class TestLagContextRequirement:
    """Common values need timing context to count as cited."""

    def test_chunk68_case_no_longer_cites(self):
        # The observed v28 false positive: beta-estimation prose containing
        # 'one month' cited lag=1 for 26 characteristics.
        text = ("use daily stock returns during one month (t+1) or several "
                "months (t+1 to t+12) to calculate realized betas")
        assert not _months_was_cited(mk(text), 1, require_context=True)

    def test_genuine_lag_statement_cites(self):
        assert _months_was_cited(
            mk("characteristics are lagged by one month before portfolio formation"),
            1, require_context=True,
        )
        assert _months_was_cited(
            mk("we skip one month between measurement and formation"),
            1, require_context=True,
        )

    def test_lag_word_boundary(self):
        # 'flagged' must not count as lag context.
        assert not _months_was_cited(
            mk("observations flagged within one month of issuance are removed"),
            1, require_context=True,
        )

    def test_value_still_required_with_context(self):
        # Context alone is not enough; the value phrase must be present too.
        assert not _months_was_cited(
            mk("characteristics are lagged before portfolio formation"),
            2, require_context=True,
        )

    def test_lookback_behaviour_unchanged(self):
        # Lookback citations do not require context (no observed failures;
        # distinctive window phrases are self-identifying).
        assert _months_was_cited(
            mk("volatility over the trailing 24-month window"), 24
        )


class TestBoundarySafety:
    """Numeric variants must respect digit boundaries."""

    def test_zero_months_never_cited(self):
        # The observed v29 residual: '0 month' matched inside '60 months'
        # in a chunk that also contained 'lagged' (real chunks 182/186 case).
        text = "returns on Mkt-RF and lagged VIX, run over the past 60 months"
        assert not _months_was_cited(mk(text), 0, require_context=True)
        assert not _months_was_cited(mk(text), 0)

    def test_one_month_not_matched_inside_21_months(self):
        assert not _months_was_cited(
            mk("characteristics lagged over the past 21 months"), 1,
            require_context=True,
        )

    def test_genuine_matches_survive_boundary_fix(self):
        assert _months_was_cited(
            mk("characteristics are lagged by 1 month before formation"), 1,
            require_context=True,
        )
        assert _months_was_cited(mk("a trailing 24-month window"), 24)
        assert _months_was_cited(mk("the five-year change in profitability"), 60)

    def test_negative_months_never_cited(self):
        assert not _months_was_cited(mk("any text with -3 months"), -3)


# ---------------------------------------------------------------------------
# evidence sweep
# ---------------------------------------------------------------------------

class TestEvidenceSweep:
    def test_all_scalar_metadata_fields_have_queries(self):
        assert len(_SCALAR_METADATA_FIELDS) == 6
        for f in _SCALAR_METADATA_FIELDS:
            assert FIELD_FALLBACK_QUERIES.get(f), f"no fallback queries for {f}"

    def test_record_evidence_chunks_no_targeting_side_effect(self):
        tr = ProvenanceTracker()
        before = set(tr.targeted_field_tokens)
        tr.record_evidence_chunks(
            ["date_range_start"], [mk("Our data set starts in December of 1999", 1)]
        )
        assert tr.targeted_field_tokens == before
        got = tr.get_chunks_for_field(
            "data_specification.date_range_start", "data_specification"
        )
        assert len(got) == 1

    def test_record_evidence_chunks_deduplicates(self):
        tr = ProvenanceTracker()
        c = mk("Our data set starts in December of 1999", 7)
        tr.record_evidence_chunks(["date_range_start"], [c])
        tr.record_evidence_chunks(["date_range_start"], [c])  # same index again
        got = tr.get_chunks_for_field(
            "data_specification.date_range_start", "data_specification"
        )
        assert len(got) == 1

    def test_sweep_executes_and_merges(self):
        # Execution test: real BM25 index over a synthetic corpus; the sweep
        # must visit every scalar metadata field, run retrieval, and merge
        # chunks into the evidence set without marking fields targeted.
        corpus = [
            mk("Our main data set starts in December of 1999 and ends in 2020.", 0),
            mk("The sample period ends in December 2020 for all series.", 1),
            mk("The out-of-sample evaluation period begins after the burn-in.", 2),
            mk("We assume one-way transaction costs of 19 basis points.", 3),
            mk("The DtS floor is set to 0.25 in the denominator.", 4),
            mk("A minimum of 36 training months precedes the first prediction.", 5),
        ]
        bm25 = build_bm25_index(corpus)
        tr = ProvenanceTracker()

        n = run_evidence_sweep(tr, corpus, bm25, dense_index=None, top_k=3)

        assert n > 0, "sweep retrieved nothing"
        assert tr.targeted_field_tokens == set(), "sweep must not target fields"
        # Every scalar metadata field must have received evidence chunks
        # (small corpus: BM25 returns hits for each field's queries).
        for f in sorted(_SCALAR_METADATA_FIELDS):
            section = (
                "data_specification" if f.startswith("date_range")
                else "evaluation_specification" if f in ("oos_start_date", "transaction_cost_bps")
                else "estimation_specification" if f == "min_training_periods"
                else "return_construction_specification"
            )
            got = tr.get_chunks_for_field(f"{section}.{f}", section)
            assert got, f"no evidence chunks recorded for {f}"
