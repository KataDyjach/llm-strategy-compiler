"""
Per-characteristic definition pass: unit tests.

The pass answers the measured finding that one prompt under-commits ~30
definitions at once. These tests pin its contract:

1. Only characteristics with null definition fields are targeted; the
   constant instrument is never targeted.
2. The merge is fill-if-null: an existing extracted value is never
   overwritten, and a null in the response never erases anything.
3. Citations from the focused response land in the run accumulator under
   characteristic[NAME].field paths, never in the spec.
4. A parse error on one characteristic leaves it unchanged and does not
   abort the pass.
5. Generalisability guard: no paper-specific token appears in the prompt
   templates; the characteristic names in the prompt come from the spec.
"""

from __future__ import annotations

import json

from llm_pipeline.stage1_extraction import char_pass as cp
from llm_pipeline.stage1_extraction.chunking import Chunk
from llm_pipeline.stage1_extraction.schema import StrategySpec


def _minimal_spec(chars: list[dict]) -> StrategySpec:
    return StrategySpec.model_validate({
        "strategy_name": "test",
        "source_paper": "Author (2020)",
        "data_specification": {},
        "characteristic_specification": {"characteristics": chars},
        "estimation_specification": {
            "model_type": "IPCA", "estimation_window": "expanding",
        },
        "return_construction_specification": {"return_type": "credit_excess"},
        "portfolio_construction_specification": {
            "formation_type": "quintile", "long_fraction": 0.2,
            "rebalancing_freq": "monthly",
        },
        "evaluation_specification": {"oos_window_type": "expanding"},
    })


def _char(name: str, **kw) -> dict:
    base = {"name": name, "representation": "continuous",
            "scale": "rank / (N+1) - 0.5"}
    base.update(kw)
    return base


CHUNKS = [Chunk(text="Alpha is defined as x divided by y.",
                section="Appendix A", chunk_type="text", index=7)]


def _fixed_retrieval(monkeypatch):
    monkeypatch.setattr(cp, "retrieve_chunks",
                        lambda bm25, chunks, queries, top_k: CHUNKS)


class TestTargeting:

    def test_constant_never_targeted(self, monkeypatch):
        _fixed_retrieval(monkeypatch)
        calls = []

        def llm(system, user, model, max_tokens, usage_accumulator=None):
            calls.append(user)
            return '```json\n{"name": "Alpha", "formula": null}\n```'

        spec = _minimal_spec([
            _char("Alpha"),
            _char("Constant", representation="constant"),
        ])
        cp.run_char_pass(spec, CHUNKS, bm25=object(), llm=llm)
        assert len(calls) == 1
        assert "Alpha" in calls[0]

    def test_fully_populated_char_skipped(self, monkeypatch):
        _fixed_retrieval(monkeypatch)
        calls = []

        def llm(system, user, model, max_tokens, usage_accumulator=None):
            calls.append(user)
            return '```json\n{"name": "Alpha"}\n```'

        spec = _minimal_spec([_char(
            "Alpha", description="Alpha measures x relative to y.",
            formula="x/y", transformation="log", lookback_months=6,
            encoding_notes="n", derived_from=["Beta"],
        ), _char("Beta")])
        cp.run_char_pass(spec, CHUNKS, bm25=object(), llm=llm)
        # Only Beta (still null in target fields) receives a call.
        assert len(calls) == 1 and "Beta" in calls[0]

    def test_no_bm25_skips_pass(self):
        spec = _minimal_spec([_char("Alpha")])
        out, summary = cp.run_char_pass(spec, CHUNKS, bm25=None)
        assert summary["calls"] == 0
        assert out.model_dump() == spec.model_dump()


class TestMerge:

    def test_fills_null_formula_and_records_citation(self, monkeypatch):
        _fixed_retrieval(monkeypatch)

        def llm(system, user, model, max_tokens, usage_accumulator=None):
            return ('```json\n'
                    + json.dumps({
                        "name": "Alpha", "formula": "x / y",
                        "transformation": None, "lookback_months": None,
                        "encoding_notes": None, "derived_from": None,
                        "citations": {"characteristic[Alpha].formula": [7]},
                    })
                    + '\n```')

        spec = _minimal_spec([_char("Alpha")])
        cits: dict = {}
        out, summary = cp.run_char_pass(
            spec, CHUNKS, bm25=object(), citations_accumulator=cits, llm=llm
        )
        alpha = out.characteristic_specification.characteristics[0]
        assert alpha.formula == "x / y"
        assert summary["fields_filled"] == 1
        assert cits == {"characteristic[Alpha].formula": [7]}
        # Citations never leak into the spec JSON.
        assert "citations" not in out.model_dump_json()

    def test_never_overwrites_existing_value(self, monkeypatch):
        _fixed_retrieval(monkeypatch)

        def llm(system, user, model, max_tokens, usage_accumulator=None):
            return ('```json\n{"name": "Alpha", "formula": "WRONG", '
                    '"lookback_months": 99}\n```')

        spec = _minimal_spec([_char("Alpha", formula="x/y")])
        out, _ = cp.run_char_pass(spec, CHUNKS, bm25=object(), llm=llm)
        alpha = out.characteristic_specification.characteristics[0]
        # formula was non-null → untouched; lookback was null → filled.
        assert alpha.formula == "x/y"
        assert alpha.lookback_months == 99

    def test_pass_is_idempotent(self, monkeypatch):
        """
        Property: running the pass twice with the same deterministic model
        changes nothing on the second run. Guaranteed by fill-if-null — the
        second run may re-ask about still-null fields, but a deterministic
        model returns the same nulls, so the spec is a fixed point.
        """
        _fixed_retrieval(monkeypatch)

        def llm(system, user, model, max_tokens, usage_accumulator=None):
            return ('```json\n{"name": "Alpha", "formula": "x / y", '
                    '"description": null, "transformation": null}\n```')

        spec = _minimal_spec([_char("Alpha")])
        once, _ = cp.run_char_pass(spec, CHUNKS, bm25=object(), llm=llm)
        twice, summary2 = cp.run_char_pass(once, CHUNKS, bm25=object(), llm=llm)
        assert twice.model_dump() == once.model_dump()
        assert summary2["fields_filled"] == 0

    def test_parse_error_leaves_char_unchanged(self, monkeypatch):
        _fixed_retrieval(monkeypatch)

        def llm(system, user, model, max_tokens, usage_accumulator=None):
            return "no json here"

        spec = _minimal_spec([_char("Alpha")])
        out, summary = cp.run_char_pass(spec, CHUNKS, bm25=object(), llm=llm)
        assert summary["parse_errors"] == 1
        assert out.characteristic_specification.characteristics[0].formula is None


class TestGeneralisability:

    def test_templates_contain_no_paper_tokens(self):
        text = (cp.CHAR_PASS_SYSTEM + cp.CHAR_PASS_USER_TEMPLATE
                + " ".join(cp._FIELD_LINES.values()))
        for token in ("KPP", "Kelly", "Palhares", "Pruitt", "bond", "IPCA",
                      "thirty", "30"):
            assert token.lower() not in text.lower(), (
                f"paper- or domain-specific token {token!r} in char-pass "
                "prompt text; the pass must generalise across papers"
            )

    def test_queries_are_name_parameterised(self):
        qs = cp._definition_queries("Book leverage")
        assert all("book leverage" in q for q in qs)
