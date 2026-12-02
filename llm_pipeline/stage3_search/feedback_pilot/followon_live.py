"""Explicitly opt into one separately budgeted, versioned live repetition on the released search table."""
import argparse
import json
import math
import os
from pathlib import Path

from llm_pipeline.stage3_search.v46 import runner as protocol

from . import followon, table

LIVE_ARCHIVE = Path("results/stage3/feedback_live_20261128")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paid", action="store_true", required=True)
    p.add_argument("--opening", choices=tuple(followon.ARMS), required=True)
    p.add_argument("--repetition", type=int, required=True, help="New repetition ID (2 or later), or the same ID to resume.")
    p.add_argument("--portfolio", choices=("both",), required=True)
    p.add_argument("--max-usd", type=float, required=True, help="Single combined ceiling, divided equally between portfolios.")
    p.add_argument("--purpose", choices=("separate-pilot", "confirmatory"), required=True,
                   help="Set prospectively. Only confirmatory runs are eligible for the primary analysis.")
    args = p.parse_args(argv)
    if args.repetition < 2 or not math.isfinite(args.max_usd) or args.max_usd <= 0:
        p.error("Use a positive finite spending limit and repetition ID of 2 or above")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        p.exit(2, "No ANTHROPIC_API_KEY in this terminal environment. No request dispatched.\n")

    root = Path(__file__).resolve().parents[3]
    print("Verifying the released search-period table.", flush=True)
    evaluator = table.open_table(root)
    results = followon._run_repetition(root / LIVE_ARCHIVE, args.repetition, args.opening, evaluator,
                                       lambda _: protocol.AnthropicAdapter(), args.max_usd, args.purpose)
    print(json.dumps({"repetition": args.repetition, "opening": args.opening, "purpose": args.purpose,
                      "estimated_usd_by_portfolio": {s: result["api_usage"]["usd"] for s, result in results.items()}}))


if __name__ == "__main__":
    main()
