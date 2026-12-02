"""Reasoning summaries are requested for the two conditions of the frozen design and for no other condition, by both runners."""
from pathlib import Path

from llm_pipeline.stage2_codegen import ab_spec

ROOT = Path(__file__).resolve().parents[1]


def test_summaries_are_requested_for_the_frozen_conditions_only():
    for source in ab_spec.FROZEN:
        assert ab_spec.thinking_for(source) == {"thinking": {"type": "adaptive", "display": "summarized"}}
    for source in ab_spec.OVERLAY_SOURCES:
        assert ab_spec.thinking_for(source) == {}
    assert ab_spec.thinking_for("ledger") == {}


def test_the_setting_is_a_copy_so_a_run_cannot_change_it():
    first = ab_spec.thinking_for("frozen_a")
    first["thinking"]["display"] = "omitted"
    assert ab_spec.thinking_for("frozen_a")["thinking"]["display"] == "summarized"


def test_both_runners_pass_the_setting_and_can_start_at_a_later_attempt():
    for name in ("run_l1.py", "run_levels.py"):
        text = (ROOT / "llm_pipeline/stage2_codegen" / name).read_text()
        assert text.count("extra.update(ab_spec.thinking_for(args.source))") == 1, name
        assert "--first-run" in text, name
        assert 'range(getattr(args, "first_run", 1), args.runs + 1)' in text, name
