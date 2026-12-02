"""Live entrypoint for Stage 3 with recoverable, journaled dispatch. No automatic retries."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from llm_pipeline.stage3_search.v46 import runner
from . import followon, followon_live, recovery, table

LIVE_ARCHIVE = Path("results/stage3/feedback_live_journaled_20261128")


def pinned_adapter(folder, strategy):
    marker = folder / "dispatch_protocol.json"
    if not marker.exists() and any(folder.glob("*/intents/*.json")):
        raise RuntimeError("This archive already used an earlier dispatch protocol. Retain its original launcher.")
    freeze, = folder.glob("repetition_*_freeze.json")
    expected = {"version": 1, "freeze_sha256": hashlib.sha256(freeze.read_bytes()).hexdigest(),
                "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (Path(__file__), Path(recovery.__file__))}}
    recovery.record(marker, expected)
    return recovery.JournalAdapter(folder / strategy, runner.AnthropicAdapter())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid", action="store_true", required=True)
    parser.add_argument("--opening", choices=tuple(followon.ARMS), required=True)
    parser.add_argument("--repetition", type=int, required=True)
    parser.add_argument("--portfolio", choices=("both",), required=True)
    parser.add_argument("--max-usd", type=float, required=True, help="Combined limit shared equally by the two portfolios.")
    parser.add_argument("--purpose", choices=("separate-pilot", "confirmatory"), required=True)
    args = parser.parse_args(argv)
    if args.repetition < 2 or not math.isfinite(args.max_usd) or args.max_usd <= 0:
        parser.error("Choose repetition 2 or later and a positive finite spending limit.")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        parser.exit(2, "ANTHROPIC_API_KEY missing. No request dispatched.\n")
    root = Path(__file__).resolve().parents[3]
    archive = root / LIVE_ARCHIVE
    folder = archive / f"rep_{args.repetition:03d}" / args.opening
    prior = root / followon_live.LIVE_ARCHIVE / f"rep_{args.repetition:03d}" / args.opening
    if any(prior.glob("repetition_*_freeze.json")) or any(prior.glob("*/intents/*.json")) or any(prior.glob("*/replies/*.json")):
        parser.exit(2, f"This repetition and opening already exist in the earlier live archive: {prior}.\n")
    results = followon._run_repetition(archive, args.repetition, args.opening, table.open_table(root),
                                       lambda strategy: pinned_adapter(folder, strategy), args.max_usd, args.purpose)
    print(json.dumps({"repetition": args.repetition, "opening": args.opening, "purpose": args.purpose,
                      "estimated_usd_by_portfolio": {s: record["api_usage"]["usd"] for s, record in results.items()}}))


if __name__ == "__main__":
    main()
