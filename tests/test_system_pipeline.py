"""
System test: the pipeline end to end with a stubbed language model.

Few, slow, and run as a final check before declaring a version releasable.  Its
purpose is different from the unit suite: it does not test whether any
component's logic is right, it tests that the components are WIRED together and
that data flows between them as expected.

It exists because two whole-pipeline faults reached the point of being found by
a real run: an import-breaking typo in schema.py, and a summary block
referencing path variables deleted during a refactor.  Neither was visible to a
unit test, and both cost an API call and several minutes to discover.

The stub is supplied through the `llm` port on run_extraction and run_agentic,
so no network access and no API key are needed.

    pytest -m system
"""

from __future__ import annotations

import json

import pytest

from llm_pipeline.stage1_extraction.chunking import Chunk

pytestmark = pytest.mark.system


# ---------------------------------------------------------------------------
# The stub
# ---------------------------------------------------------------------------

_STUB_SPEC = {
    "strategy_name": "Stub strategy",
    "source_paper": "Stub Paper (2024)",
    "data_specification": {
        "date_range_start": "2000-01",
        "date_range_end": "2020-12",
        "universe_rules": ["corporate bonds"],
    },
    "characteristic_specification": {
        "characteristics": [
            {"name": "Spread", "representation": "continuous",
             "scale": "rank / (N+1) - 0.5", "scale_type": "rank_normalized_half",
             "lag_months": 1},
            {"name": "Mom 6m", "representation": "continuous",
             "scale": "rank / (N+1) - 0.5", "scale_type": "rank_normalized_half",
             "lookback_months": 6, "lag_months": 2},
        ]
    },
    "estimation_specification": {
        "model_type": "IPCA", "n_factors_K": 5, "min_training_periods": 36,
        "estimation_window": "expanding", "factor_mean_spec": "constant",
        "intercept": False,
    },
    "return_construction_specification": {
        "return_type": "credit_excess",
        "hedging_approach": "duration-matched",
        "scaling_method": "duration_times_spread",
        "scaling_floor": 0.25,
    },
    "portfolio_construction_specification": {
        "formation_type": "quintile", "long_fraction": 0.2,
        "short_fraction": 0.2, "rebalancing_freq": "monthly",
        "weighting": "equal",
    },
    "evaluation_specification": {
        "oos_window_type": "expanding",
        "performance_metrics": [
            {"name": "gross_sharpe", "metric_type": "portfolio_performance"},
        ],
        "transaction_cost_bps": 19.0,
        "benchmark": "zero",
    },
}


class StubLLM:
    """
    Deterministic stand-in for call_claude.

    Returns a fixed specification, records every call, and accumulates token
    usage exactly as the real adapter does, so the metadata path is exercised.
    """

    def __init__(self, response: dict | None = None):
        self.response = response if response is not None else _STUB_SPEC
        self.calls: list[dict] = []

    def __call__(self, *, system: str, user: str, model: str,
                 max_tokens: int = 0, usage_accumulator=None, **kw) -> str:
        self.calls.append({"system": system[:80], "user_len": len(user),
                           "model": model})
        if usage_accumulator is not None:
            usage_accumulator.append({"input_tokens": 100, "output_tokens": 50})
        return "```json\n" + json.dumps(self.response) + "\n```"


# ---------------------------------------------------------------------------
# Fixture document
# ---------------------------------------------------------------------------

def _fixture_chunks() -> list[Chunk]:
    return [
        Chunk(text="Our sample runs from January 2000 to December 2020.",
              section="3. Data", chunk_type="text", index=0, doc_item_type="text"),
        Chunk(text="We use five latent factors (K = 5).",
              section="2. Model", chunk_type="equation", index=1,
              doc_item_type="formula"),
        Chunk(text="Portfolios are formed on quintiles and rebalanced monthly, "
                   "equal weighted within each leg.",
              section="4. Portfolios", chunk_type="text", index=2,
              doc_item_type="text"),
        Chunk(text="Transaction costs are assumed to be 19 basis points.",
              section="5. Costs", chunk_type="text", index=3,
              doc_item_type="text"),
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestExtractionWiring:
    """The LLM port and the spec-validation path."""

    def test_stub_drives_extraction_without_network(self, tmp_path, monkeypatch):
        from llm_pipeline.stage1_extraction.extract import RunState, run_extraction

        st = RunState()
        st.chunks = _fixture_chunks()
        st.context = "\n\n".join(f"[CHUNK {c.index}] {c.text}" for c in st.chunks)
        st.usage_accumulator = []
        st.run_citations = {}

        stub = StubLLM()
        st = run_extraction(
            st, pdf_path=tmp_path / "paper.pdf",
            output_path=tmp_path / "strategy_spec_vtest.json",
            model="stub-model", citation=None, save_raw=False, llm=stub,
        )

        assert len(stub.calls) == 1, "extraction should make exactly one call"
        assert st.spec is not None
        assert st.spec.estimation_specification.n_factors_K == 5
        assert len(st.spec.characteristic_specification.characteristics) == 2

    def test_usage_is_accumulated(self, tmp_path):
        from llm_pipeline.stage1_extraction.extract import RunState, run_extraction

        st = RunState()
        st.chunks = _fixture_chunks()
        st.context = "ctx"
        st.usage_accumulator = []
        st.run_citations = {}
        run_extraction(st, tmp_path / "p.pdf", tmp_path / "strategy_spec_vtest.json",
                       "stub-model", None, False, llm=StubLLM())
        assert st.usage_accumulator == [{"input_tokens": 100, "output_tokens": 50}]

    def test_spec_is_written_to_disk(self, tmp_path):
        from llm_pipeline.stage1_extraction.extract import RunState, run_extraction

        out = tmp_path / "strategy_spec_vtest.json"
        st = RunState()
        st.chunks = _fixture_chunks()
        st.context = "ctx"
        st.usage_accumulator = []
        st.run_citations = {}
        run_extraction(st, tmp_path / "p.pdf", out, "stub-model", None, False,
                       llm=StubLLM())
        assert out.exists()
        assert json.loads(out.read_text())["estimation_specification"]["n_factors_K"] == 5


class TestDownstreamWiring:
    """Consistency, reporting and the artefact set, on a real extracted spec."""

    def _spec(self, tmp_path):
        from llm_pipeline.stage1_extraction.extract import RunState, run_extraction
        st = RunState()
        st.chunks = _fixture_chunks()
        st.context = "ctx"
        st.usage_accumulator = []
        st.run_citations = {}
        return run_extraction(st, tmp_path / "p.pdf",
                              tmp_path / "strategy_spec_vtest.json",
                              "stub-model", None, False, llm=StubLLM())

    def test_consistency_runs_clean_on_a_coherent_spec(self, tmp_path):
        from llm_pipeline.stage1_extraction.consistency import ConsistencyChecker
        st = self._spec(tmp_path)
        errors = [i for i in ConsistencyChecker().run(st.spec)
                  if i.severity.value == "ERROR"]
        assert errors == [], f"unexpected ERRORs: {[e.description for e in errors]}"

    def test_reporting_writers_produce_their_artefacts(self, tmp_path):
        from llm_pipeline.stage1_extraction.reporting import (
            environment_manifest, write_characteristic_coverage,
        )
        st = self._spec(tmp_path)
        out = tmp_path / "strategy_spec_vtest.json"

        path, counts = write_characteristic_coverage(st.spec, out)
        assert path.exists()
        assert counts["total"] == 2 and counts["complete"] == 2

        pdf = tmp_path / "p.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        manifest = environment_manifest(pdf)
        assert len(manifest["pdf_sha256"]) == 64
        json.dumps(manifest)  # must be serialisable into config

    def test_compare_runs_reads_what_the_pipeline_writes(self, tmp_path, monkeypatch):
        """
        The end-to-end contract that matters for Chapter 5: specs written by the
        pipeline must be loadable and comparable by the measurement instrument.
        """
        from llm_pipeline.stage1_extraction import compare_runs as cr
        monkeypatch.setattr(cr, "RESULTS_DIR", tmp_path)

        for v in ("vt1", "vt2", "vt3"):
            st = self._spec(tmp_path)
            (tmp_path / f"strategy_spec_{v}.json").write_text(
                st.spec.model_dump_json(indent=2), encoding="utf-8")
            (tmp_path / f"config_{v}.json").write_text(json.dumps({
                "pdf": "p.pdf", "model": "stub-model",
                "retrieval_mode": "hybrid", "retrieval_top_k": 8,
                "environment": {"chunks_cache_sha256": "same",
                                "chunks_cache_version": "v2",
                                "git_commit": "abc"},
            }), encoding="utf-8")

        result = cr.stability(["vt1", "vt2", "vt3"])
        assert result["family_identity"]["family_verified"] is True
        assert result["agreement_rate"] == 1.0
        assert result["agreement_rate_inclusive"] == 1.0
        assert result["n_fields_total"] > 0


class TestFailureIsVisible:
    """A broken response must fail loudly, not produce a half-built spec."""

    def test_malformed_response_raises(self, tmp_path):
        from llm_pipeline.stage1_extraction.extract import RunState, run_extraction

        class Broken(StubLLM):
            def __call__(self, **kw):
                return "no json here at all"

        st = RunState()
        st.chunks = _fixture_chunks()
        st.context = "ctx"
        st.usage_accumulator = []
        st.run_citations = {}
        with pytest.raises(Exception):
            run_extraction(st, tmp_path / "p.pdf",
                           tmp_path / "strategy_spec_vtest.json",
                           "stub-model", None, False, llm=Broken())

    def test_schema_violation_is_rejected(self, tmp_path):
        from llm_pipeline.stage1_extraction.extract import RunState, run_extraction

        bad = json.loads(json.dumps(_STUB_SPEC))
        del bad["estimation_specification"]["model_type"]  # required field

        st = RunState()
        st.chunks = _fixture_chunks()
        st.context = "ctx"
        st.usage_accumulator = []
        st.run_citations = {}
        with pytest.raises(Exception):
            run_extraction(st, tmp_path / "p.pdf",
                           tmp_path / "strategy_spec_vtest.json",
                           "stub-model", None, False, llm=StubLLM(bad))
