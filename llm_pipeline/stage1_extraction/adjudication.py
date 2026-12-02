"""
adjudication.py — recording human resolution of flagged ambiguity.

The pipeline compiles a paper into a specification without a human writing
extraction code, retrieval queries, or specification JSON.  It does not resolve
every ambiguity automatically, and it should not: where the vote is contested,
where a value is agreed everywhere but supported nowhere, or where a
characteristic appears in only some runs, an automatic rule would encode a
judgement into an artifact that claims to be extracted.

So the division is: the pipeline TRIAGES, a human ADJUDICATES, and the
adjudication is recorded here.  The recording is the point.  An untracked manual
edit makes the specification unreproducible and the claim "fully automatic"
false in an undetectable way.  A recorded adjudication makes the intervention
countable: "of N fields, k required human resolution, each with a stated
reason" is a stronger and more defensible claim than either alternative.

Flow
----
    consensus run
        -> consensus_spec_provenance.json         (what was flagged)
    build_adjudication_sheet(provenance)
        -> adjudication_<tag>.json                (one entry per flagged item,
                                                   decision: PENDING)
    [human edits the file, setting decision and reason]
    apply_adjudications(spec, sheet)
        -> corrected spec + audit record

Design notes
------------
- An entry is never applied while its decision is PENDING, so an unreviewed
  sheet cannot silently alter a specification.
- ACCEPT is recorded explicitly rather than implied by absence, so the
  distinction between "reviewed and agreed" and "not reviewed" survives.
- Sheets are keyed to the consensus tag, so an adjudication cannot be carried
  from one run family to another without the mismatch being visible.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Optional

#: Decisions a human may record against a flagged item.
#:
#: PENDING is the initial state and is never applied: an unreviewed sheet must
#: not alter a specification.  ACCEPT is explicit rather than implied by
#: absence, so "reviewed and agreed" is distinguishable from "not reviewed".
DECISIONS = ("PENDING", "ACCEPT", "OVERRIDE", "REMOVE", "DEFER")

#: Flag categories, in the order they should be reviewed.  Ordering is by how
#: much a wrong resolution costs: an unsupported consumed field is more
#: consequential than a cosmetic name alignment.
FLAG_KINDS = (
    "unverifiable_consumed",     # Stage 2 reads it; verification could not score it
    "evidence_conflict",         # the SOURCE supports multiple distinct values
    "null_consumed",             # Stage 2 reads it; every run returned null
    "unanimous_uncited",         # agreed by every run, cited by none
    "contested_consumed",        # split vote on a field Stage 2 reads
    "minority_characteristic",   # found by a minority of runs
    "name_alignment",            # raw names aligned only after normalisation
    "contested_other",           # split vote on a field Stage 2 does not read
)


def build_adjudication_sheet(
    provenance: dict,
    consensus_tag: str,
    existing: Optional[dict] = None,
) -> dict:
    """
    Collect every flagged item from a consensus provenance log into one sheet.

    Merges with an existing sheet when given, so re-running consensus does not
    discard decisions already made: an item whose key is unchanged keeps its
    decision, and only new items appear as PENDING.  Without this, any re-run
    would silently reset the review state.

    Returns the sheet dict; the caller writes it.
    """
    prior = {e["key"]: e for e in (existing or {}).get("items", [])}
    items: list[dict] = []

    def _add(kind: str, key: str, detail: dict) -> None:
        entry = {
            "key": key,
            "kind": kind,
            "decision": "PENDING",
            "reason": "",
            "value": None,
            **detail,
        }
        if key in prior:
            # Preserve a decision already recorded for this exact item.
            for f in ("decision", "reason", "value", "adjudicated_on"):
                if f in prior[key]:
                    entry[f] = prior[key][f]
        items.append(entry)

    # Fields Stage 2 reads that verification could not score at all.
    #
    # Listed FIRST, and listed even though nothing flagged them, because their
    # silence is the problem. A field the two verification tracks cannot express
    # a claim about produces no verdict, and a report that simply omits it reads
    # identically to a report on a field that verified cleanly. Cleared and
    # unchecked must not look the same to a human reviewer, so the unchecked
    # ones are named.
    #
    # A field is unverifiable here when it holds a non-null value for which no
    # claim can be built and the lexical track has no anchor or no value
    # variant. Null-valued fields are excluded: there is nothing to verify, and
    # including them would bury the real cases.
    for e in provenance.get("unverifiable_consumed") or []:
        _add("unverifiable_consumed", f"unverifiable:{e['field']}", {
            "field": e["field"],
            "extracted_value": e.get("value"),
            "reason_unverifiable": e.get("reason", ""),
            "note": ("Stage 2 reads this field and no verification track could "
                     "score it, so no evidence was gathered for or against the "
                     "value. This is NOT a clean verification; it is an absence "
                     "of one, and only a reader of the paper can resolve it."),
        })

    # Fields where the SOURCE DOCUMENT itself supports multiple distinct
    # values (EvidenceConflictDetector, aggregated across the family). The
    # vote cannot see this class: nine runs can agree on a value whose
    # document support is contradictory. Resolution is a human reading, and
    # recording it is the point — the KPP date_range_start case (main text:
    # December 1999; table notes: January 1999) is the motivating instance.
    for e in provenance.get("evidence_conflicts") or []:
        _add("evidence_conflict", f"conflict:{e['field']}", {
            "field": e["field"],
            "candidates": e.get("candidates"),
            "chunks": e.get("chunks"),
            "runs_reporting": e.get("runs_reporting"),
            "note": ("Retrieved passages support more than one value. Decide "
                     "which reading is authoritative, and record why; if the "
                     "field was also voted or overridden, this item documents "
                     "that the ambiguity is the source's, not the pipeline's."),
        })

    # Consumed fields null in the consensus. A unanimous null is triply
    # invisible (no vote, no verification, no citation), and factor_mean_spec
    # proved the class can hide a paper-stated value. The reviewer records
    # for each whether the null is right (the paper is silent) or a miss.
    for e in provenance.get("null_consumed") or []:
        _add("null_consumed", f"null:{e['field']}", {
            "field": e["field"],
            "note": ("Stage 2 consumes this field and every run returned "
                     "null. Decide: ACCEPT if the paper genuinely does not "
                     "state it (Stage 2 falls back to its documented "
                     "default), or OVERRIDE with the stated value and its "
                     "passage if extraction missed it."),
        })

    for e in provenance.get("unanimous_uncited") or []:
        _add("unanimous_uncited", f"unanimous:{e['field']}", {
            "field": e["field"],
            "extracted_value": e.get("value"),
            "note": e.get("note", ""),
        })

    for v in provenance.get("votes") or []:
        field = v.get("field")
        if not field or "winner" not in v:
            continue
        kind = ("contested_consumed" if v.get("consumed_by_stage2")
                else "contested_other")
        _add(kind, f"vote:{field}", {
            "field": field,
            "margin": v.get("margin"),
            "winner": v.get("winner"),
            "values": v.get("values"),
        })

    for e in provenance.get("minority_characteristics") or []:
        _add("minority_characteristic", f"minority:{e['characteristic']}", {
            "characteristic": e["characteristic"],
            "support": e.get("support"),
            "present_in": e.get("present_in"),
            "absent_from": e.get("absent_from"),
        })

    for e in provenance.get("name_alignments") or []:
        _add("name_alignment", f"alignment:{e['normalised']}", {
            "normalised": e["normalised"],
            "raw_names": e.get("raw_names"),
        })

    order = {k: i for i, k in enumerate(FLAG_KINDS)}
    items.sort(key=lambda e: (order.get(e["kind"], 99), e["key"]))

    return {
        "consensus_tag": consensus_tag,
        "generated_on": date.today().isoformat(),
        "n_items": len(items),
        "n_pending": sum(1 for e in items if e["decision"] == "PENDING"),
        "decisions_permitted": list(DECISIONS),
        "instructions": (
            "Set 'decision' on each item and give a 'reason'. ACCEPT keeps the "
            "consensus result; OVERRIDE replaces it with 'value'; REMOVE drops "
            "the characteristic; DEFER records that the item was seen and left "
            "unresolved. PENDING items are never applied. Items of kind "
            "'unverifiable_consumed' carry NO machine evidence either way: "
            "deciding them requires reading the source document."
        ),
        "items": items,
    }


def adjudication_summary(sheet: dict) -> dict:
    """
    Counts by decision and by kind, for the run metadata.

    This is the statistic that supports the automation claim: how many fields a
    run required a human to resolve, out of how many. Reported rather than
    asserted.
    """
    by_decision: dict[str, int] = {d: 0 for d in DECISIONS}
    by_kind: dict[str, int] = {k: 0 for k in FLAG_KINDS}
    for e in sheet.get("items", []):
        by_decision[e.get("decision", "PENDING")] = (
            by_decision.get(e.get("decision", "PENDING"), 0) + 1)
        by_kind[e.get("kind", "contested_other")] = (
            by_kind.get(e.get("kind", "contested_other"), 0) + 1)
    total = len(sheet.get("items", []))
    return {
        "adjudication_items": total,
        "adjudication_pending": by_decision.get("PENDING", 0),
        "adjudication_resolved": total - by_decision.get("PENDING", 0),
        "adjudication_by_decision": by_decision,
        "adjudication_by_kind": by_kind,
    }


def apply_adjudications(spec: dict, sheet: dict) -> tuple[dict, list[dict]]:
    """
    Apply resolved adjudications to a consensus specification.

    Returns (new_spec, applied) where applied records every change made, with
    the reason given.  The input spec is not mutated.

    Only OVERRIDE and REMOVE change anything.  ACCEPT and DEFER are recorded as
    reviewed without effect, and PENDING is skipped: an item nobody has judged
    must not alter the specification, which is why the sheet is generated with
    PENDING rather than a default that would apply itself.

    An OVERRIDE whose target path does not exist is reported as failed rather
    than ignored, since a silently unapplied override would leave the
    specification and the audit record disagreeing.
    """
    out = json.loads(json.dumps(spec))
    applied: list[dict] = []

    for e in sheet.get("items", []):
        decision = e.get("decision", "PENDING")
        if decision in ("PENDING", "ACCEPT", "DEFER"):
            continue

        record = {
            "key": e["key"],
            "kind": e["kind"],
            "decision": decision,
            "reason": e.get("reason", ""),
        }

        if decision == "OVERRIDE":
            ok = _set_path(out, e.get("field", ""), e.get("value"))
            record["field"] = e.get("field")
            record["new_value"] = e.get("value")
            record["applied"] = ok
            if not ok:
                record["error"] = "path not found in specification"

        elif decision == "REMOVE":
            name = e.get("characteristic")
            chars = out.get("characteristic_specification", {}).get("characteristics", [])
            before = len(chars)
            out["characteristic_specification"]["characteristics"] = [
                c for c in chars if c.get("name") != name
            ]
            record["characteristic"] = name
            record["applied"] = len(
                out["characteristic_specification"]["characteristics"]) < before
            if not record["applied"]:
                record["error"] = "characteristic not found"

        applied.append(record)

    return out, applied


def _set_path(spec: dict, path: str, value: Any) -> bool:
    """Set a dotted or characteristic[...] path. False if the path is absent."""
    if not path:
        return False
    if path.startswith("characteristic["):
        # The sub-field is what follows the CLOSING BRACKET, not the first dot:
        # characteristic names themselves contain dots ("Mom. 6m log(Spread)"),
        # so splitting on the first dot truncated the name and wrote the value
        # under a junk key while reporting success. Found by a dry-run whose
        # override reported applied=True with the target field unchanged.
        close = path.index("]")
        name = path[len("characteristic["):close]
        rest = path[close + 1:]
        sub = rest[1:] if rest.startswith(".") and len(rest) > 1 else None
        if sub is None:
            return False
        for c in spec.get("characteristic_specification", {}).get("characteristics", []):
            if c.get("name") == name:
                c[sub] = value
                return True
        return False
    parts = path.split(".", 1)
    if len(parts) == 2 and isinstance(spec.get(parts[0]), dict):
        if parts[1] not in spec[parts[0]]:
            return False
        spec[parts[0]][parts[1]] = value
        return True
    if path in spec:
        spec[path] = value
        return True
    return False


def write_sheet(sheet: dict, path: Path) -> Path:
    path.write_text(json.dumps(sheet, indent=2, default=str), encoding="utf-8")
    pending = sheet["n_pending"]
    print(f"      Adjudication      : {path}  "
          f"({sheet['n_items']} item(s), {pending} pending)")
    if pending:
        print(f"      [ACTION] {pending} flagged item(s) await review; "
              "PENDING items are not applied.")
    return path


def read_sheet(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
#
# Mirrors the consensus.py CLI so the whole adjudication flow is three terminal
# commands rather than a Python session:
#
#   python -m llm_pipeline.stage1_extraction.consensus v36 v36b ... \
#       --output results/stage1/consensus_spec_v36.json
#   python -m llm_pipeline.stage1_extraction.adjudication build v36
#   [human edits results/stage1/adjudication_v36.json]
#   python -m llm_pipeline.stage1_extraction.adjudication apply v36
#
# `build` is idempotent over human edits: re-running it after consensus is
# rebuilt merges by item key, so recorded decisions survive and only genuinely
# new items appear as PENDING.

if __name__ == "__main__":
    import argparse
    import sys

    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    _RESULTS = _PROJECT_ROOT / "results" / "stage1"

    ap = argparse.ArgumentParser(
        description="Build or apply the human adjudication sheet for a "
                    "consensus specification.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="collect flagged items into a sheet")
    p_build.add_argument("tag", help="consensus tag, e.g. v36")
    p_build.add_argument("--provenance", type=Path, default=None,
                         help="default: results/stage1/consensus_spec_<tag>_provenance.json")

    p_apply = sub.add_parser("apply", help="apply resolved decisions to the spec")
    p_apply.add_argument("tag", help="consensus tag, e.g. v36")
    p_apply.add_argument("--spec", type=Path, default=None,
                         help="default: results/stage1/consensus_spec_<tag>.json")
    p_apply.add_argument("--output", type=Path, default=None,
                         help="default: results/stage1/consensus_spec_<tag>_adjudicated.json")

    args = ap.parse_args()
    sheet_path = _RESULTS / f"adjudication_{args.tag}.json"

    if args.command == "build":
        prov_path = args.provenance or (
            _RESULTS / f"consensus_spec_{args.tag}_provenance.json")
        if not prov_path.exists():
            sys.exit(f"no provenance log at {prov_path}; run consensus first")
        provenance = json.loads(prov_path.read_text(encoding="utf-8"))
        sheet = build_adjudication_sheet(
            provenance, args.tag, existing=read_sheet(sheet_path))
        write_sheet(sheet, sheet_path)

    elif args.command == "apply":
        spec_path = args.spec or (_RESULTS / f"consensus_spec_{args.tag}.json")
        out_path = args.output or (
            _RESULTS / f"consensus_spec_{args.tag}_adjudicated.json")
        maybe_sheet = read_sheet(sheet_path)
        if maybe_sheet is None:
            sys.exit(f"no adjudication sheet at {sheet_path}; run build first")
        sheet = maybe_sheet
        if sheet.get("consensus_tag") != args.tag:
            sys.exit(f"sheet is keyed to {sheet.get('consensus_tag')!r}, "
                     f"not {args.tag!r}; sheets do not carry across families")
        if not spec_path.exists():
            sys.exit(f"no consensus spec at {spec_path}")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))

        new_spec, applied = apply_adjudications(spec, sheet)

        # Validate before writing: an adjudicated spec that fails the schema
        # must not exist on disk, or Stage 2 could pick it up.
        sys.path.insert(0, str(_PROJECT_ROOT))
        from llm_pipeline.stage1_extraction.schema import StrategySpec
        StrategySpec.model_validate(new_spec)

        out_path.write_text(json.dumps(new_spec, indent=2), encoding="utf-8")
        audit_path = _RESULTS / f"adjudication_{args.tag}_applied.json"
        audit_path.write_text(
            json.dumps({"summary": adjudication_summary(sheet),
                        "applied": applied}, indent=2),
            encoding="utf-8")

        s = adjudication_summary(sheet)
        print(f"  adjudicated spec : {out_path}")
        print(f"  audit record     : {audit_path}")
        print(f"  items: {s['adjudication_items']} | resolved: "
              f"{s['adjudication_resolved']} | pending (not applied): "
              f"{s['adjudication_pending']}")
        failed = [a for a in applied if a.get("applied") is False]
        if failed:
            print(f"  [WARNING] {len(failed)} override(s) failed to apply: "
                  + ", ".join(a.get("field") or a.get("characteristic", "?")
                              for a in failed))
