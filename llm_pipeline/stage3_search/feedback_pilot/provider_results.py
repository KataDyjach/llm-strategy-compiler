"""Print results from the random opening for each portfolio, including OpenAI when complete."""
import argparse
import json
from pathlib import Path

from llm_pipeline.stage3_search.evaluator import search
from . import followon, openai_comparison, random_financial, recoverable_live, recovery


def checked_scores(directory, arm, opening):
    ledger = recovery.read(directory / f"{arm}.json")
    rows = ledger["rows"]
    width = len(opening["rows"])
    if (ledger["opening_digest"] != opening["digest"] or ledger["opening_id"] != opening["opening_id"]
            or len(rows) != search.CAP or [r["slot"] for r in rows] != list(range(1, search.CAP + 1))
            or any(any(row[k] != original[k] for k in original)
                   for row, original in zip(rows[:width], opening["rows"], strict=True))):
        raise ValueError(f"Different opening or incomplete trial history in {directory}/{arm}")
    summary = search.summary(rows)
    saved = recovery.read(directory / "result.json")["arms"][arm]
    if saved != json.loads(json.dumps(summary)):
        raise ValueError(f"Saved result disagrees with {directory}/{arm}.json")
    best = summary["incumbents"][search.CAP]
    return best["score_millionths"], best["slot"]


def comparison(root, repetition, model):
    branch = Path(f"rep_{repetition:03d}") / "random"
    claude = root / recoverable_live.LIVE_ARCHIVE / branch
    financial = root / random_financial.LIVE_ARCHIVE / branch
    source_freeze = claude / f"repetition_{repetition:02d}_freeze.json"
    rich_freeze = financial / source_freeze.name
    if recovery.read(rich_freeze)["source_freeze_sha256"] != followon.file_digest(source_freeze):
        raise ValueError("Claude archives do not share a source")
    if model is not None:
        if model in ("", ".", "..") or Path(model).name != model:
            raise ValueError("Invalid model identifier")
        gpt = root / openai_comparison.LIVE_ARCHIVE / model / branch
        if not all((gpt / s / "result.json").is_file() for s in followon.STRATEGIES):
            raise ValueError(f"Both live OpenAI portfolio results are required in {gpt}")
        freeze = recovery.read(gpt / "freeze.json")
        refs = freeze["openings_and_comparators"]
        if (freeze["offline"] or freeze["settings"]["model"] != model
                or refs["scalar_freeze_sha256"] != followon.file_digest(source_freeze)
                or refs["financial_freeze_sha256"] != followon.file_digest(rich_freeze)):
            raise ValueError("OpenAI results reference a different experiment")
    report = []
    for s in followon.STRATEGIES:
        opening = recovery.read(claude / s / "opening.json")
        report.append(f"{s.title()} — search-period net Sharpe through trial {search.CAP}")
        arms = [("Random", claude, "random"), ("TPE", claude, "tpe_random_start"),
                ("Claude with net Sharpe", claude, "scalar"), ("Claude with the financial report", financial, "financial")]
        if model is not None:
            arms.extend([(f"{model} with net Sharpe", gpt, "scalar"),
                         (f"{model} with the financial report", gpt, "financial")])
        scores = []
        for label, base, arm in arms:
            score, first = checked_scores(base / s, arm, opening)
            report.append(f"  {label:<50} {score / 1e6:.6f}   first reached on trial {first}")
            scores.append(score)
        if model is not None:
            for i, condition in enumerate(("net Sharpe", "financial report")):
                difference = (scores[4+i] - scores[2+i]) / 1e6
                report.append(f"  OpenAI minus Claude with {condition}: {difference:+.6f}")
    return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetition", type=int, required=True)
    parser.add_argument("--model", help="Include this completed OpenAI API run")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    try:
        print(comparison(root, args.repetition, args.model))
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
