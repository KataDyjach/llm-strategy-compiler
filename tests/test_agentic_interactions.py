"""
The repair loop's control flow, tested through the LLM port.

agentic.py holds the loop's control code: how many iterations run, when the
loop stops, what it sends the model.  None of that is observable from the
returned specification — the question "did this object do its job?" is answered by who it TALKED TO, not by
its return value.

So the collaborator is replaced with a Mock, and the assertions are about the
messages sent: call count, arguments, and the absence of calls that should not
happen.  Mock verifies interactions the way a mockery does: `call_count` and
`call_args` are the expectations, checked after the trigger.

Run with: pytest tests/test_agentic_interactions.py -v
"""

from __future__ import annotations

import json
from unittest.mock import Mock

from llm_pipeline.stage1_extraction.agentic import check_coverage
from llm_pipeline.stage1_extraction.chunking import Chunk
from llm_pipeline.stage1_extraction.schema import CharacteristicDef

from test_consistency import _make_spec


def _response(payload: dict | None = None) -> str:
    """A well-formed model reply, as the repair prompt expects it."""
    return "```json\n" + json.dumps(payload or {}) + "\n```"


def _mock_llm(payload: dict | None = None) -> Mock:
    """
    Test double standing in for call_claude.

    Mock records every call, so the test can assert on the conversation rather
    than on internal state.
    """
    return Mock(return_value=_response(payload))


def _char(name="Spread", **kw):
    base = dict(representation="continuous", scale="rank / (N+1) - 0.5",
                lag_months=1)
    base.update(kw)
    return CharacteristicDef(name=name, **base)


# ---------------------------------------------------------------------------
# check_coverage: which fields the loop will chase
# ---------------------------------------------------------------------------

class TestCoverageTargeting:
    """
    What the loop decides to ask about.  A wrong decision here costs an API
    call per iteration and can overwrite a correct value, so the conditions are
    asserted individually.
    """

    def test_complete_spec_chases_nothing_it_cannot_find(self):
        spec = _make_spec()
        spec.data_specification.data_source = "TRACE"
        # signal_definition joined the chase list in v38; a complete spec
        # states its ranking signal.
        spec.portfolio_construction_specification.signal_definition = (
            "expected excess return z' Gamma lambda"
        )
        assert check_coverage(spec) == []

    def test_missing_factor_mean_is_chased_for_a_latent_factor_model(self):
        """Null though the paper states it — so chase."""
        spec = _make_spec(model_type="IPCA")
        spec.data_specification.data_source = "TRACE"
        spec.estimation_specification.factor_mean_spec = None
        assert "factor_mean_spec" in check_coverage(spec)

    def test_missing_factor_mean_is_not_chased_for_a_sort_paper(self):
        """A portfolio sort has no factor-mean dynamic; chasing it would burn
        an iteration per paper searching for text that does not exist."""
        spec = _make_spec(model_type="quintile sort", n_factors_K=None)
        spec.data_specification.data_source = "TRACE"
        spec.estimation_specification.factor_mean_spec = None
        assert "factor_mean_spec" not in check_coverage(spec)

    def test_missing_signal_definition_is_chased(self):
        spec = _make_spec()
        spec.data_specification.data_source = "TRACE"
        assert "signal_definition" in check_coverage(spec)

    def test_missing_burn_in_is_chased_for_a_sequential_scheme(self):
        spec = _make_spec(min_training_periods=None)
        spec.data_specification.data_source = "TRACE"
        assert "min_training_periods" in check_coverage(spec)

    def test_missing_burn_in_is_not_chased_for_full_sample_estimation(self):
        """
        A full-sample estimation has no burn-in to find, so chasing it would
        spend an iteration searching for text that does not exist.
        """
        spec = _make_spec(min_training_periods=None)
        spec.data_specification.data_source = "TRACE"
        spec.estimation_specification.estimation_window = "full-sample"
        assert "min_training_periods" not in check_coverage(spec)

    def test_factor_count_is_chased_for_a_factor_model(self):
        spec = _make_spec(model_type="IPCA", n_factors_K=None)
        spec.data_specification.data_source = "TRACE"
        assert "n_factors_K" in check_coverage(spec)

    def test_factor_count_is_not_chased_for_a_regression(self):
        spec = _make_spec(model_type="OLS", n_factors_K=None)
        spec.data_specification.data_source = "TRACE"
        assert "n_factors_K" not in check_coverage(spec)

    def test_scaling_floor_is_not_chased_when_returns_are_unscaled(self):
        spec = _make_spec()
        spec.data_specification.data_source = "TRACE"
        spec.return_construction_specification.scaling_method = "none"
        spec.return_construction_specification.scaling_floor = None
        assert "scaling_floor" not in check_coverage(spec)

    def test_scaling_floor_is_chased_when_returns_are_scaled(self):
        spec = _make_spec()
        spec.data_specification.data_source = "TRACE"
        spec.return_construction_specification.scaling_method = "duration_times_spread"
        spec.return_construction_specification.scaling_floor = None
        assert "scaling_floor" in check_coverage(spec)

    def test_point_in_time_characteristic_does_not_trigger_a_lookback_chase(self):
        """
        A coupon has no aggregation window.  Flagging it would produce a repair
        iteration per run looking for a window the paper never states.
        """
        spec = _make_spec(characteristics=[_char("Coupon", lookback_months=None)])
        spec.data_specification.data_source = "TRACE"
        assert "characteristic_lookback_months" not in check_coverage(spec)

    def test_momentum_at_the_default_lag_is_chased(self):
        spec = _make_spec(characteristics=[
            _char("Mom 6m", lookback_months=6, lag_months=1)])
        spec.data_specification.data_source = "TRACE"
        assert "lag_months" in check_coverage(spec)


# ---------------------------------------------------------------------------
# The port itself
# ---------------------------------------------------------------------------

class TestPortSubstitution:
    """
    The property that makes all of the above testable: the model is reached
    through an injected parameter, not an import.
    """

    def test_extraction_accepts_a_substitute_model(self, tmp_path):
        from llm_pipeline.stage1_extraction.extract import RunState, run_extraction
        llm = _mock_llm(_make_spec().model_dump())
        st = RunState()
        st.chunks = [Chunk(text="x", index=0)]
        st.context = "ctx"
        st.usage_accumulator = []
        st.run_citations = {}
        run_extraction(st, __import__("pathlib").Path("p.pdf"),
                       tmp_path / "strategy_spec_v.json",
                       "stub", None, False, llm=llm)
        assert llm.call_count == 1

    def test_extraction_sends_the_structured_prompt(self, tmp_path):
        """Asserts on the message, not on the result: the system prompt must be
        the SCoT template, not the repair template."""
        from llm_pipeline.stage1_extraction.extract import RunState, run_extraction
        from llm_pipeline.stage1_extraction.prompts import SCOT_SYSTEM
        llm = _mock_llm(_make_spec().model_dump())
        st = RunState()
        st.chunks = [Chunk(text="x", index=0)]
        st.context = "ctx"
        st.usage_accumulator = []
        st.run_citations = {}
        run_extraction(st, __import__("pathlib").Path("p.pdf"),
                       tmp_path / "strategy_spec_v.json",
                       "stub", None, False, llm=llm)
        assert llm.call_args.kwargs["system"] == SCOT_SYSTEM

    def test_extraction_passes_the_requested_model_through(self, tmp_path):
        from llm_pipeline.stage1_extraction.extract import RunState, run_extraction
        llm = _mock_llm(_make_spec().model_dump())
        st = RunState()
        st.chunks = [Chunk(text="x", index=0)]
        st.context = "ctx"
        st.usage_accumulator = []
        st.run_citations = {}
        run_extraction(st, __import__("pathlib").Path("p.pdf"),
                       tmp_path / "strategy_spec_v.json",
                       "claude-test-model", None, False, llm=llm)
        assert llm.call_args.kwargs["model"] == "claude-test-model"

    def test_disabled_repair_makes_no_call_at_all(self, tmp_path):
        """
        The clearest interaction assertion available: when repair is off, the
        collaborator must never be contacted.
        """
        from llm_pipeline.stage1_extraction.extract import RunState, run_agentic
        llm = _mock_llm()
        st = RunState()
        st.spec = _make_spec()
        run_agentic(st, tmp_path / "strategy_spec_v.json",
                    "stub", agentic=False, agentic_max_iter=3, top_k=8, llm=llm)
        llm.assert_not_called()

    def test_parser_port_accepts_a_substitute(self):
        """
        The second port.  With both in place the pipeline is reachable with no
        external dependency: no Docling, no network.
        """
        import inspect
        from llm_pipeline.stage1_extraction.extract import run_retrieval
        assert "parser" in inspect.signature(run_retrieval).parameters

    def test_both_ports_default_to_the_real_adapters(self):
        """Injection must not change production behaviour."""
        import inspect
        from llm_pipeline.stage1_extraction.chunking import parse_pdf_cached
        from llm_pipeline.stage1_extraction.extract import run_extraction, run_retrieval
        from llm_pipeline.stage1_extraction.prompts import call_claude
        assert inspect.signature(run_extraction).parameters["llm"].default is call_claude
        assert inspect.signature(run_retrieval).parameters["parser"].default \
            is parse_pdf_cached
