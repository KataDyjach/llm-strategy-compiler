"""Further repetitions with one language-model method: Sharpe-only Claude, from a Claude opening or a random opening.

Random search and TPE continue from the same opening as in the earlier repetitions. The expanded-feedback
continuation is not collected. Prompt, model, evaluator, budget and seeds follow the journaled launcher, and the
search environment is compared with the manifests of repetition 4 before any request is sent.

Check only (no request, no cost):
    python -B -m llm_pipeline.stage3_search.feedback_pilot.sharpe_only_runs --check
Paid, one repetition and opening. The limit covers both portfolios and has to exceed the expected spending (about
USD 1.36 per portfolio at most so far) by the reserve for one pending reply (about USD 0.27 per portfolio):
    python -B -u -m llm_pipeline.stage3_search.feedback_pilot.sharpe_only_runs --paid --opening llm --repetition 8 \
        --portfolio both --max-usd 3.5 --purpose confirmatory
Extend the spending limit of a repetition that was frozen too low (recorded beside the freeze, which is not altered):
    python -B -m llm_pipeline.stage3_search.feedback_pilot.sharpe_only_runs --extend-ceiling 7 llm 0.25
Graceful stop before the next request: create the file STOP in the repetition folder
    results/stage3/feedback_live_journaled_20261128/rep_007/llm/STOP
"""
from decimal import Decimal
from pathlib import Path
import sys
import tempfile

from . import calls as call_module, followon, recoverable_live, recovery, table

FIRST_NEW = 7
COMPARE = ("anthropic", "cap", "evaluator", "max_tokens", "model", "optuna", "prices", "thinking",
           "prompt_sources", "prompt_version", "sources", "opening_successes", "seed")
# One model continuation for either opening source. The local methods are unchanged.
followon.ARMS = {source: (local, ("scalar",)) for source, (local, _) in followon.ARMS.items()}

EXTENSION = "ceiling_extension.json"
MAX_EXTENSION = Decimal("0.5")


class _Calls(call_module.PilotCalls):
    """The launcher's spending guard, with a recorded extension of its limit where one exists.

    Before each request the guard requires the amount spent plus a reserve for one more reply (about USD 0.27) to stay
    within the limit frozen in the manifest. A limit set from expected spending alone therefore stops a search a few
    trials before its end. The frozen manifest is left as it is; an extension is a separate record in the repetition folder."""

    def __init__(self, root, adapter, ceiling_usd, *, stop_path=None):
        note = Path(root).parent / EXTENSION
        if note.is_file():
            ceiling_usd = float(Decimal(str(ceiling_usd)) + Decimal(recovery.read(note)["added_usd_per_portfolio"]))
        super().__init__(root, adapter, ceiling_usd, stop_path=stop_path)


call_module.PilotCalls = _Calls


def extend_ceiling(root, repetition, opening, added):
    added = Decimal(added)
    folder = root / recoverable_live.LIVE_ARCHIVE / f"rep_{repetition:03d}" / opening
    if repetition < FIRST_NEW or opening not in followon.ARMS or not (Decimal(0) < added <= MAX_EXTENSION):
        raise SystemExit(f"Expected a repetition from {FIRST_NEW}, a known opening and an amount up to USD {MAX_EXTENSION}.")
    freeze = recovery.read(folder / f"repetition_{repetition:02d}_freeze.json")
    frozen = Decimal(str(freeze["accounting_ceiling_usd"])) / len(followon.STRATEGIES)
    recovery.record(folder / EXTENSION, {
        "repetition": repetition, "opening_source": opening, "frozen_usd_per_portfolio": str(frozen),
        "added_usd_per_portfolio": str(added), "effective_usd_per_portfolio": str(frozen + added),
        "reason": "The frozen limit was set from expected spending and did not include the reserve for one pending reply "
                  "that the guard requires before each request. Prompt, model, budget of trials and seeds are unchanged."})
    return frozen + added


def check(root):
    """Freeze a scratch copy and compare the search environment with the archived repetition 4."""
    evaluator = table.open_table(root)
    compared = 0
    for opening in followon.ARMS:
        with tempfile.TemporaryDirectory() as scratch:
            followon.freeze_repetition(Path(scratch), FIRST_NEW, opening, evaluator, 3.0, "confirmatory")
            for strategy in followon.STRATEGIES:
                current = recovery.read(Path(scratch) / strategy / "manifest.json")
                reference = recovery.read(root / recoverable_live.LIVE_ARCHIVE / "rep_004" / opening / strategy / "manifest.json")
                different = [k for k in COMPARE if current[k] != reference[k]]
                if different:
                    raise ValueError(f"The search environment differs from repetition 4 ({opening}, {strategy}): {different}")
                if current["arms"] != [*followon.ARMS[opening][0], "scalar"] or reference["arms"][:3] != current["arms"]:
                    raise ValueError(f"Unexpected methods for the {opening} opening: {current['arms']}")
                compared += 1
    return compared


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[3]
    if argv[:1] == ["--extend-ceiling"] and len(argv) == 4:
        limit = extend_ceiling(root, int(argv[1]), argv[2], argv[3])
        print(f"Recorded: repetition {argv[1]}, {argv[2]} opening, spending limit now USD {limit} per portfolio. No request was sent.")
        return
    if argv == ["--check"]:
        print(f"Ready: {check(root)} manifests equal those of repetition 4 in model, prompt, sources, evaluator and budget; "
              "methods are random search, TPE and Sharpe-only Claude. No request was sent.")
        return
    if "--repetition" not in argv or int(argv[argv.index("--repetition") + 1]) < FIRST_NEW:
        raise SystemExit(f"Use --check, or a new repetition number from {FIRST_NEW} with the options of the journaled launcher.")
    check(root)
    recoverable_live.main(argv)


if __name__ == "__main__":
    main()
