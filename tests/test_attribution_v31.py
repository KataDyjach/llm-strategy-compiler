"""
Behavioural tests for the v31 semantic attribution layer (report-only).

Covers claim templating, sentence-scoped lexical verification, verdict
logic, UNCITED detection for EXPLICIT fields, and calibration sheet
generation.  NLI scoring is exercised only through its graceful-fallback
path (no model download in the test environment).
"""

import warnings

warnings.filterwarnings("ignore")

from llm_pipeline.stage1_extraction.attribution import (
    build_citation_report,
    build_claim,
    lexical_supported,
    make_calibration_sheet,
    normalise_field_path,
    parse_chunk_ids,
    split_sentences,
    _verdict,
)
from llm_pipeline.stage1_extraction.chunking import Chunk
from tests.test_consistency import _make_spec


def mk(text: str, index: int = 0) -> Chunk:
    return Chunk(text=text, section="", chunk_type="text", index=index)


class TestModelOutputParsing:
    """Formats observed in the first v31 run's actual citations object."""

    def test_chunk_id_string_forms(self):
        assert parse_chunk_ids(["chunk 046"]) == [46]
        assert parse_chunk_ids(["chunk 010", "chunk 090"]) == [10, 90]
        assert parse_chunk_ids(["046", 46, "[chunk 046]"]) == [46, 46, 46]
        assert parse_chunk_ids([]) == []
        assert parse_chunk_ids(None) == []

    def test_canonical_path_kept(self):
        spec = _make_spec(model_type="IPCA", n_factors_K=5)
        # only valid if the fixture has the characteristic; format handling
        # is what is under test, so use a scalar path for the kept case:
        assert normalise_field_path(
            "estimation_specification.n_factors_K", spec
        ) == "estimation_specification.n_factors_K"

    def test_array_index_path_resolved_to_name(self, ):
        spec = _make_spec(model_type="IPCA", n_factors_K=5)
        name0 = spec.characteristic_specification.characteristics[0].name
        assert normalise_field_path(
            "characteristic_specification.characteristics[0].lookback_months", spec
        ) == f"characteristic[{name0}].lookback_months"

    def test_evidence_snippet_citations_skipped(self):
        spec = _make_spec(model_type="IPCA", n_factors_K=5)
        assert normalise_field_path(
            "characteristic_specification.characteristics[0].evidence_snippet", spec
        ) is None

    def test_dotted_and_bare_characteristic_names(self):
        spec = _make_spec(model_type="IPCA", n_factors_K=5)
        name0 = spec.characteristic_specification.characteristics[0].name
        assert normalise_field_path(
            f"characteristics.{name0}.lag_months", spec
        ) == f"characteristic[{name0}].lag_months"
        assert normalise_field_path(
            f"{name0}.lag_months", spec
        ) == f"characteristic[{name0}].lag_months"

    def test_bare_scalar_field_resolved_to_section(self):
        spec = _make_spec(model_type="IPCA", n_factors_K=5)
        assert normalise_field_path("oos_start_date", spec) == \
            "evaluation_specification.oos_start_date"

    def test_unresolvable_ids_yield_uncited_not_unsupported(self):
        spec = _make_spec(model_type="IPCA", n_factors_K=5)
        report = build_citation_report(
            {"estimation_specification.n_factors_K": ["chunk 999"]},
            spec, [], nli=None)
        rec = next(r for r in report
                   if r.field_path == "estimation_specification.n_factors_K")
        assert rec.verdict == "UNCITED"


class TestStatedFilterValidator:
    """Negative check for stated-restriction fields (automated, paper-agnostic
    logic, no manual country_filter override)."""

    def test_genuine_filter_statement_supported(self):
        from llm_pipeline.stage1_extraction.attribution import stated_filter_supported
        txt = "We restrict the sample to US-domiciled issuers throughout."
        assert stated_filter_supported(
            "data_specification.country_filter", "US", [txt]) is True

    def test_property_mention_not_supported(self):
        from llm_pipeline.stage1_extraction.attribution import stated_filter_supported
        # The KPP case: US indices are used, but no country FILTER is stated.
        txt = ("We work from the set of bonds belonging to the Bank of America "
               "US High Yield and Investment Grade indices.")
        assert stated_filter_supported(
            "data_specification.country_filter", "US", [txt]) is False

    def test_pronoun_us_does_not_false_positive(self):
        # The bare token "us" collides with the English
        # pronoun after lowercasing; combined with a restriction verb this
        # falsely matched on the evaluation paper. Must return False.
        from llm_pipeline.stage1_extraction.attribution import stated_filter_supported
        for txt in [
            "This approach allows us to exclude noisy observations.",
            "The methodology requires us to limit the estimation window.",
            "These filters let us retain only liquid bonds.",
        ]:
            assert stated_filter_supported(
                "data_specification.country_filter", "US", [txt]) is False

    def test_null_value_abstains(self):
        from llm_pipeline.stage1_extraction.attribution import stated_filter_supported
        assert stated_filter_supported(
            "data_specification.country_filter", None, ["anything"]) is None

    def test_non_filter_field_abstains(self):
        from llm_pipeline.stage1_extraction.attribution import stated_filter_supported
        assert stated_filter_supported(
            "estimation_specification.n_factors_K", 5, ["five factors"]) is None

    def test_report_enforces_over_attribution(self):
        # country_filter='US' with no filtering statement anywhere must be
        # UNSUPPORTED and enforceable — no manual override needed.
        spec = _make_spec(model_type="IPCA", n_factors_K=5)
        spec.data_specification.country_filter = "US"
        chunks = [mk("We use US corporate bond indices as the universe.", 0)]
        report = build_citation_report({}, spec, chunks, nli=None)
        rec = next(r for r in report
                   if r.field_path == "data_specification.country_filter")
        assert rec.verdict == "UNSUPPORTED"
        assert rec.would_enforce is True


class TestClaims:
    def test_lookback_claim(self):
        c = build_claim("characteristic[Bond volatility].lookback_months", 24)
        assert "Bond volatility" in c and "24 months" in c

    def test_scalar_date_claim_prose(self):
        c = build_claim("data_specification.date_range_start", "1999-12")
        assert "December 1999" in c

    def test_k_claim_word_form(self):
        c = build_claim("estimation_specification.n_factors_K", 5)
        assert "5" in c and "five" in c

    def test_null_and_unknown_fields(self):
        assert build_claim("characteristic[X].lookback_months", None) is None
        assert build_claim("data_specification.country_filter", "US") is None


class TestSentenceScopedLexical:
    def test_genuine_definition_supported(self):
        # Name and window statement in one sentence — the VaR definition.
        text = ("Value-at-risk is the second lowest credit excess return over "
                "the past 36 months, with a minimum of 24 months. VIX beta is "
                "the sum of coefficients on current and lagged VIX.")
        assert lexical_supported(
            "characteristic[Value-at-risk].lookback_months", 36, [text]) is True

    def test_burnin_caption_not_supported(self):
        # The v30 false positive: '36 months' in the OOS caption, no VaR anchor.
        text = ("The first out-of-sample test observation is 36 months after "
                "the start of our sample.")
        assert lexical_supported(
            "characteristic[Value-at-risk].lookback_months", 36, [text]) is False

    def test_cross_sentence_not_supported(self):
        # Anchor and window in different sentences must not support.
        text = ("Book leverage follows Asness, Frazzini, and Pedersen. "
                "Returns are measured over the past 12 months.")
        assert lexical_supported(
            "characteristic[Book leverage].lookback_months", 12, [text]) is False

    def test_abbreviation_protected_name(self):
        # 'Mom. 6m' must survive sentence splitting.
        text = "Mom. 6m equity is 6-2 momentum of the firm's stock returns."
        sents = split_sentences(text)
        assert len(sents) == 1
        assert lexical_supported(
            "characteristic[Mom. 6m equity].lookback_months", 6, [text]) is True

    def test_boolean_fields_are_nli_only(self):
        assert lexical_supported(
            "estimation_specification.intercept", False, ["zero-alpha model"]) is None


class TestVerdictLogic:
    def test_agreement_positive(self):
        assert _verdict(True, 0.95) == "SUPPORTED"

    def test_agreement_negative(self):
        assert _verdict(False, 0.05) == "UNSUPPORTED"

    def test_disagreement_lexical_primacy_calibrated(self):
        # Calibrated policy (v31b gold sample): lexical verdict stands when
        # the tracks disagree; NLI dissent is recorded via the stored score.
        assert _verdict(True, 0.05) == "SUPPORTED"
        assert _verdict(False, 0.95) == "UNSUPPORTED"

    def test_disagreement_flagged_uncalibrated(self):
        assert _verdict(True, 0.05, calibrated=False) == "DISAGREE"
        assert _verdict(False, 0.95, calibrated=False) == "DISAGREE"

    def test_lexical_only_fallback(self):
        assert _verdict(True, None) == "SUPPORTED"
        assert _verdict(False, None) == "UNSUPPORTED"

    def test_unscored(self):
        assert _verdict(None, None) == "UNSCORED"


class TestReport:
    def _spec(self):
        # _make_spec provides a valid StrategySpec fixture from the
        # consistency tests; K and dates are set there.
        return _make_spec(model_type="IPCA", n_factors_K=5)

    def test_cited_field_verified_against_chunk(self):
        spec = self._spec()
        chunks = [mk("The model uses five factors in its benchmark specification.", 7)]
        report = build_citation_report(
            {"estimation_specification.n_factors_K": [7]}, spec, chunks, nli=None)
        rec = next(r for r in report
                   if r.field_path == "estimation_specification.n_factors_K")
        assert rec.lexical_supported is True
        assert rec.verdict == "SUPPORTED"
        assert rec.would_enforce is False

    def test_wrong_citation_unsupported(self):
        spec = self._spec()
        chunks = [mk("This passage discusses transaction costs only.", 3)]
        report = build_citation_report(
            {"estimation_specification.n_factors_K": [3]}, spec, chunks, nli=None)
        rec = next(r for r in report
                   if r.field_path == "estimation_specification.n_factors_K")
        assert rec.verdict == "UNSUPPORTED"

    def test_report_only_never_mutates_spec(self):
        spec = self._spec()
        before = spec.model_dump_json()
        build_citation_report(
            {"estimation_specification.n_factors_K": [3]}, spec,
            [mk("irrelevant", 3)], nli=None)
        assert spec.model_dump_json() == before

    def test_uncited_explicit_field_two_condition_rule(self):
        # Two-condition enforcement (calibrated): an UNCITED EXPLICIT field is
        # enforceable only when the GLOBAL audit also finds no support
        # (fabrication); with global support it is a recoverable miscitation;
        # with no template (global None) enforcement abstains conservatively.
        spec = self._spec()
        report = build_citation_report({}, spec, [], nli=None)
        uncited = [r for r in report if r.verdict == "UNCITED"]
        assert uncited, "fixture should yield UNCITED explicit fields"
        for r in uncited:
            if r.global_supported is False:
                assert r.would_enforce
            else:
                assert not r.would_enforce

    def test_calibration_sheet_written(self, tmp_path):
        spec = self._spec()
        chunks = [mk("The model uses five factors.", 7)]
        report = build_citation_report(
            {"estimation_specification.n_factors_K": [7]}, spec, chunks, nli=None)
        out = tmp_path / "sheet.md"
        n = make_calibration_sheet(report, chunks, out,
                                   include_verdicts=("DISAGREE", "SUPPORTED"))
        assert out.exists() and n >= 1
        content = out.read_text()
        assert "n_factors_K" in content and "Your verdict" in content
