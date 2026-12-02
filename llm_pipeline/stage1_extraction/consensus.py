"""
consensus.py — canonical specification construction.

Builds the canonical Stage 2 input from N configuration-identical runs:

  1. CONSENSUS: field-wise majority vote across the ENFORCED specifications
     (enforcement has already nulled fabrications per the calibrated
     two-condition rule, run by run).
  2. OVERRIDES: documented corrections for errors consensus cannot catch —
     systematic, signal-driven drift such as over-attribution (a true
     contextual fact recorded as a stated rule). Every override carries a
     justification and is recorded in the provenance log.

Outputs: the canonical spec JSON and a provenance log recording every vote
margin, every override, and every free-text field's source.

Usage:
    python -m llm_pipeline.stage1_extraction.consensus v31 v31b v31c \
        --overrides results/stage1/consensus_overrides_kpp.json \
        --output results/stage1/consensus_spec_kpp.json
"""

from __future__ import annotations

import argparse
import json
import sys
import re
from typing import Any
from collections import Counter
from pathlib import Path

from llm_pipeline.stage1_extraction.reporting import CONSUMED_FIELDS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "stage1"

# Free-text fields excluded from voting (differ across runs by construction);
# taken from the first version tag and recorded as such in provenance.
_FREE_TEXT_FIELDS = {"extraction_notes", "strategy_name"}

#: Characteristic sub-fields excluded from voting, each with its reason.
#:
#: Voting iterates the characteristic's own keys rather than a fixed list, so a
#: schema addition is voted on automatically.  A whitelist here is worse than
#: elsewhere: consensus_spec.json is the artifact Stage 2 reads, so an unvoted
#: field is not merely unmeasured, it is taken verbatim from a single run with
#: no majority behind it and no entry in the provenance log.
_CHAR_NO_VOTE: frozenset[str] = frozenset({
    "name",             # the identity key; voting on it would rename the entry
    "evidence_snippet", # verbatim quoted text; varies with retrieval ordering
    "confidence",       # an assessment of the value, not the value
    "encoding_notes",   # free prose by design
})

#: Characteristic leaf fields Stage 2 reads.  Mirrors compare_runs so the two
#: layers cannot diverge; test_consensus_and_comparison_treat_characteristics_
#: alike enforces it.
_CONSUMED_CHAR_LEAVES: frozenset[str] = frozenset({
    "name", "representation", "scale", "scale_type",
    "lookback_months", "lag_months",
    "transformation", "derived_from", "formula",
})

_PUNCT_RE = re.compile(r"[.,;:'\"()\[\]{}]")
_WS_RE = re.compile(r"\s+")
_CHAR_PATH_RE = re.compile(r"^characteristic\[(.*)\]\.(.+)$")


def _normalise_char_name(name: str) -> str:
    """
    Canonical key for grouping the same characteristic across runs.

    Deterministic and lexical only.  A semantic or embedding-based match would
    make the canonical specification itself stochastic, and a wrong match would
    silently merge two different signals into one voted entry.

    Normalises only what is unambiguously cosmetic: case, separator punctuation,
    whitespace.  Operators are PRESERVED, because '/', '-', '*' and '^' carry
    meaning: collapsing 'Spread/Duration' and 'Spread-Duration' would merge a
    ratio with a difference.  A false match is worse than a false non-match,
    since a non-match surfaces as a minority-supported entry a reader inspects
    while a match disappears into the specification.
    """
    return _WS_RE.sub(" ", _PUNCT_RE.sub(" ", name.casefold())).strip()


def _is_consumed(field_path: str) -> bool:
    """
    Whether Stage 2 reads this field, per contract section 2.

    Recorded on each contested vote so the provenance log can be read for what
    matters: a split on a consumed field can break code generation, a split on
    strategy_name cannot.  Defined by consumption, so no judgement is exercised.
    """
    m = _CHAR_PATH_RE.match(field_path)
    if m:
        return m.group(2) in _CONSUMED_CHAR_LEAVES
    return field_path in CONSUMED_FIELDS


def _load_enforced(version: str) -> dict:
    p = RESULTS_DIR / f"strategy_spec_{version}_enforced.json"
    if not p.exists():
        p = RESULTS_DIR / f"strategy_spec_{version}.json"
        print(f"  [WARN] no enforced spec for {version}; using extracted spec")
    return json.loads(p.read_text(encoding="utf-8"))


def _set_path(spec: dict, path: str, value) -> bool:
    """Set a dotted or characteristic[...] path in a spec dict."""
    if path.startswith("characteristic["):
        # Sub-field follows the closing bracket, not the first dot: names like
        # "Mom. 6m log(Spread)" contain dots, and splitting on the first dot
        # wrote the value under a junk key while reporting success.
        close = path.index("]")
        name = path[len("characteristic["):close]
        rest = path[close + 1:]
        if not (rest.startswith(".") and len(rest) > 1):
            return False
        sub = rest[1:]
        for c in spec["characteristic_specification"]["characteristics"]:
            if c["name"] == name:
                c[sub] = value
                return True
        return False
    parts = path.split(".", 1)
    if len(parts) == 2 and parts[0] in spec and isinstance(spec[parts[0]], dict):
        spec[parts[0]][parts[1]] = value
        return True
    if path in spec:
        spec[path] = value
        return True
    return False


def _load_assessment(version: str) -> dict:
    """Field assessments for a run, or {} if the extraction result is absent."""
    p = RESULTS_DIR / f"extraction_result_{version}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("field_assessment", {})


def _record_null_consumed(base: dict, provenance: dict) -> None:
    """
    Surface Stage-2-consumed fields that are NULL in the consensus.

    A unanimous null is triply invisible: the vote never sees it (no
    disagreement), the unverifiable list excludes it (nothing to verify), and
    the citation report has no value to check. Yet a null on a consumed field
    is a decision Stage 2 will feel — sometimes correctly (the paper states no
    convergence tolerance) and sometimes not (factor_mean_spec was stated in
    the paper and null in all nine runs of one family). This list makes a manual
    completeness scan automatic:
    every consumed null becomes a sheet item, and the human records whether
    the null is right (the paper is silent) or an extraction miss.
    """
    from llm_pipeline.stage1_extraction.reporting import CONSUMED_FIELDS

    def _get(path: str):
        cur: object = base
        for part in path.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is None:
                return None
        return cur

    for f in sorted(CONSUMED_FIELDS):
        if _get(f) is None:
            provenance["null_consumed"].append({"field": f})


def _record_evidence_conflicts(versions: list[str], provenance: dict) -> None:
    """
    Aggregate per-run EvidenceConflictDetector output into the provenance log.

    The detector (consistency.py) fires at RUN time when retrieved
    passages contain distinct candidate values for a scalar field — the KPP
    date_range_start case, where the main text says December 1999 and the
    table notes say January 1999, is exactly this class. Without this step the
    conflicts would stay inside each run's extraction result and never reach
    the adjudication sheet, so the human reviewer resolving the field would not
    see that the SOURCE DOCUMENT itself disagrees. Here conflicts are merged by field across the family (union of candidates and
    chunks, count of runs reporting) and surfaced as sheet items.

    A conflict here is about the source, not the runs: nine runs can agree
    perfectly on a value whose document support is contradictory, which is
    invisible to the vote by construction.
    """
    merged: dict[str, dict] = {}
    for v in versions:
        p = RESULTS_DIR / f"extraction_result_{v}.json"
        if not p.exists():
            continue
        for c in json.loads(p.read_text(encoding="utf-8")).get(
                "evidence_conflicts") or []:
            field = c.get("field_path")
            if not field:
                continue
            m = merged.setdefault(field, {
                "field": field, "candidates": set(), "chunks": set(),
                "runs_reporting": 0, "committed_values": set(),
            })
            m["candidates"].update(str(x) for x in c.get("candidate_values") or [])
            m["chunks"].update(c.get("chunk_indices") or [])
            m["runs_reporting"] += 1
            if c.get("extracted_value") is not None:
                m["committed_values"].add(str(c["extracted_value"]))
    for m in merged.values():
        provenance["evidence_conflicts"].append({
            "field": m["field"],
            "candidates": sorted(m["candidates"]),
            "chunks": sorted(m["chunks"]),
            "runs_reporting": m["runs_reporting"],
            "committed_values": sorted(m["committed_values"]),
        })
    provenance["evidence_conflicts"].sort(key=lambda e: e["field"])


def _record_unverifiable_consumed(base: dict, provenance: dict) -> None:
    """
    Consumed fields holding a value that no verification track can score.

    Verification asks "does a cited passage support the claim that field X has
    value V". Both tracks need that claim to exist: the lexical track needs a
    field anchor and a value-statement variant to search a sentence for, and the
    NLI track needs a templated claim to score. Where neither is available the
    field is recorded UNSCORED, which is an ABSENCE of evidence, not evidence of
    correctness.

    The two look identical in a report that lists only flagged items, so this
    names them. Cleared and unchecked must not read the same to a human.

    Scoped to non-null CONSUMED fields: a null has nothing to verify, and an
    unconsumed field cannot affect Stage 2. Derived from the schema and the
    claim machinery rather than from a hand-written list, so a field that gains
    a claim template drops off this report automatically and one that is added
    to the schema appears on it.
    """
    from llm_pipeline.stage1_extraction.attribution import (
        _anchor_terms, _value_statement_variants, build_claim,
    )

    def _get(path: str) -> Any:
        cur: Any = base
        for part in path.split("."):
            if not isinstance(cur, dict):
                return None
            cur = cur.get(part)
        return cur

    for path in sorted(CONSUMED_FIELDS):
        value = _get(path)
        if value is None:
            continue
        try:
            claim = build_claim(path, value)
            lexical = bool(_anchor_terms(path)) and bool(
                _value_statement_variants(path, value))
        except Exception:  # noqa: BLE001 - a template that raises is unusable
            claim, lexical = None, False
        if claim or lexical:
            continue
        reason = ("no claim template and no lexical anchor"
                  if not _anchor_terms(path) else "no claim template")
        provenance["unverifiable_consumed"].append({
            "field": path,
            "value": value,
            "reason": reason,
        })


def _record_unanimous_uncited(versions, specs, base, provenance) -> None:
    """
    Flag consumed fields agreed by every run and cited by none.

    Unanimity is ambiguous: it means either reliable extraction or a systematic
    error every run shares.  The vote cannot tell them apart because they look
    identical to it.  Absence of any verified citation across all runs is the
    signal that separates them, so it is recorded for a human to resolve.

    Scoped to non-null consumed fields.  A null value has nothing to support,
    and an unconsumed field cannot affect Stage 2 either way.

    Silent when no extraction_result is available, and the emptiness is
    recorded as unavailable rather than as "none found".
    """
    assessments = {v: _load_assessment(v) for v in versions}
    if not any(assessments.values()):
        provenance["unanimous_uncited"] = None  # unavailable, not empty
        return

    for path in sorted(CONSUMED_FIELDS):
        section, field = path.split(".", 1)
        values = [specs[v].get(section, {}).get(field) for v in versions]
        if values[0] is None or any(x != values[0] for x in values[1:]):
            continue  # null, or not unanimous
        statuses = {v: (assessments[v].get(path) or {}).get("evidence_status")
                    for v in versions}
        qualities = {v: (assessments[v].get(path) or {}).get("source_quality")
                     for v in versions}
        # INFERENCE (0) means no cited chunk supported the value in that run.
        if all(q in (0, "0", None) for q in qualities.values()):
            provenance["unanimous_uncited"].append({
                "field": path,
                "value": values[0],
                "consumed_by_stage2": True,
                "evidence_status": statuses,
                "note": ("agreed by every run, cited by none; consistent with a "
                         "value produced by convention or by prompt instruction "
                         "rather than read from the document"),
            })


def build_consensus(versions: list[str], overrides_path: Path | None,
                    output_path: Path) -> dict:
    specs = {v: _load_enforced(v) for v in versions}
    base = json.loads(json.dumps(specs[versions[0]]))  # deep copy of run 1
    provenance: dict = {
        "versions": versions,
        "votes": [],
        "overrides": [],
        "name_alignments": [],           # raw names that aligned after normalisation
        "minority_characteristics": [],  # found by fewer than all runs
        "unanimous_uncited": [],         # agreed everywhere, supported nowhere
        "unverifiable_consumed": [],     # Stage 2 reads it; nothing could score it
        "evidence_conflicts": [],        # distinct supported values in the SOURCE
        "null_consumed": [],             # Stage 2 reads it; every run returned null
        "free_text_source": versions[0],
    }

    # ---- field-wise majority over sections and characteristic sub-fields
    def vote(path: str, values: list, electorate: list[str] | None = None):
        """
        Field-wise majority over the runs entitled to vote on this field.

        electorate defaults to every run.  It is narrowed for a characteristic
        that only some runs found, because a run that did not find it has no
        opinion on its window rather than an opinion of None.
        """
        voters = electorate or versions
        ser = [json.dumps(v, sort_keys=True) for v in values]
        winner, count = Counter(ser).most_common(1)[0]
        if len(set(ser)) > 1:
            # consumed_by_stage2 makes the log skimmable for what matters: a 3-2
            # split on strategy_name and a 3-2 split on weighting otherwise read
            # identically, and only one of them can break code generation.
            entry = {
                "field": path,
                "consumed_by_stage2": _is_consumed(path),
                "values": {voters[i]: values[i] for i in range(len(voters))},
                "winner": json.loads(winner),
                "margin": f"{count}/{len(voters)}",
            }
            if len(voters) < len(versions):
                entry["restricted_electorate"] = voters
            provenance["votes"].append(entry)
        return json.loads(winner)

    # Every dict-valued top-level section except the characteristic list, which
    # is a list of objects and is handled separately below.  Derived from the
    # spec rather than listed, so a new schema section is voted on without a
    # code change here.
    sections = [
        k for k, v in base.items()
        if isinstance(v, dict) and k != "characteristic_specification"
    ]
    for sec in sections:
        if not isinstance(base.get(sec), dict):
            continue
        for k in base[sec]:
            vals = [specs[v].get(sec, {}).get(k) for v in versions]
            base[sec][k] = vote(f"{sec}.{k}", vals)

    # Group characteristics by NORMALISED name, so a cosmetic rename does not
    # split one characteristic into two.  Grouping by the raw name made an entry
    # that all runs found look minority-supported, and the canonical spec then
    # depended on which run happened to be listed first.
    by_name: dict[str, dict] = {}
    raw_names: dict[str, dict[str, str]] = {}
    for v in versions:
        for c in specs[v]["characteristic_specification"]["characteristics"]:
            key = _normalise_char_name(c["name"])
            by_name.setdefault(key, {})[v] = c
            raw_names.setdefault(key, {})[v] = c["name"]

    # Every alignment that required normalisation is reported, so a reader
    # confirms it rather than trusting it.  The tool proposes; it does not
    # decide.
    for key, names in sorted(raw_names.items()):
        if len(set(names.values())) > 1:
            provenance["name_alignments"].append({
                "normalised": key,
                "raw_names": names,
            })

    # Iterate every characteristic ANY run found, not run one's list.
    #
    # Iterating base's list made run one a gate on membership: a characteristic
    # two of three runs found vanished from the canonical spec, with no
    # provenance entry, whenever run one happened to miss it. That is the
    # failure the flagging below exists to prevent, and it made the canonical
    # spec depend on which run was listed first. Characteristics absent from
    # base are appended, taking their scaffold from the first run that has them
    # so the sub-field vote below has something to fill in.
    base_chars = base["characteristic_specification"]["characteristics"]
    base_keys = {_normalise_char_name(c["name"]) for c in base_chars}
    for key in sorted(by_name):
        if key in base_keys:
            continue
        first = next(v for v in versions if v in by_name[key])
        base_chars.append(json.loads(json.dumps(by_name[key][first])))

    for c in base_chars:
        variants = by_name.get(_normalise_char_name(c["name"]), {})
        if len(variants) < len(versions):
            # A characteristic found by a minority of runs is kept, but flagged.
            #
            # The majority position on a 2-of-5 characteristic is that it does
            # not exist, so retaining it because run one happened to be the base
            # is arbitrary: the canonical spec would depend on run ordering.
            # Dropping it silently would be worse, since a real characteristic
            # that retrieval reached inconsistently would vanish without trace.
            # So it is retained and recorded, and a human resolves it.
            support = len(variants)
            entry = {
                "characteristic": c["name"],
                "support": f"{support}/{len(versions)}",
                "present_in": sorted(variants),
                "absent_from": sorted(set(versions) - set(variants)),
                "minority_supported": support * 2 < len(versions),
                # True when run one did not find it. Recorded because that was
                # the case the previous implementation dropped silently.
                "absent_from_base_run": versions[0] not in variants,
            }
            provenance["minority_characteristics"].append(entry)
            if entry["minority_supported"]:
                print(f"  [MINORITY] characteristic {c['name']!r} found by only "
                      f"{support}/{len(versions)} runs; retained but unresolved")
        # Only runs that FOUND this characteristic have an opinion on its
        # fields.  Runs that lack it contribute None, and where they are a
        # majority, None wins every sub-field: the characteristic survives with
        # all values nulled, which fails schema validation and aborts the whole
        # consensus.  So the electorate is restricted to the runs that have it,
        # and the restriction is recorded on each vote.
        electorate = [v for v in versions if v in variants] or versions

        # Iterate the characteristic's own keys, excluding only what
        # _CHAR_NO_VOTE names, so a schema addition is voted on automatically.
        for sub in [k for k in c if k not in _CHAR_NO_VOTE]:
            vals = [variants.get(v, {}).get(sub) for v in electorate]
            c[sub] = vote(f"characteristic[{c['name']}].{sub}", vals,
                          electorate=electorate)

    # ---- unanimous but unsupported: the class the vote cannot see
    #
    # A field on which every run agrees is either reliably extracted or
    # systematically wrong, and the vote cannot distinguish them: consensus
    # reduces variance, not bias.  Where a prompt instruction induces an
    # inference, every run inherits it and the vote is unanimously incorrect.
    #
    # Evidence separates the two cases.  A unanimous value with no verified
    # citation in any run is exactly the profile of a value produced by
    # convention or by instruction rather than read from the paper, so it is
    # recorded for inspection.  This is a report, not a correction: nulling on
    # this signal would discard correct values committed from equations that
    # verification cannot match.
    _record_unanimous_uncited(versions, specs, base, provenance)
    _record_unverifiable_consumed(base, provenance)
    _record_evidence_conflicts(versions, provenance)
    # null_consumed is recorded AFTER the overrides below, so a field an
    # override fills (factor_mean_spec) is not flagged as null: the flag is
    # for nulls that will actually reach Stage 2.

    # ---- documented overrides (errors consensus cannot catch)
    if overrides_path and overrides_path.exists():
        overrides = json.loads(overrides_path.read_text(encoding="utf-8"))
        for o in overrides:
            ok = _set_path(base, o["field"], o["value"])
            o["applied"] = ok
            provenance["overrides"].append(o)
            status = "applied" if ok else "FAILED (path not found)"
            print(f"  override {status}: {o['field']} -> {o['value']!r}")

    _record_null_consumed(base, provenance)

    base["extraction_notes"] = (
        f"CANONICAL CONSENSUS SPECIFICATION. Constructed by field-wise majority "
        f"vote across enforced specifications from runs {', '.join(versions)} "
        f"(configuration-identical), with documented overrides recorded in the "
        f"provenance log. Free-text fields taken from {versions[0]}."
    )

    # ---- schema validation
    sys.path.insert(0, str(PROJECT_ROOT))
    from llm_pipeline.stage1_extraction.schema import StrategySpec
    StrategySpec.model_validate(base)
    print("  schema validation: OK")

    output_path.write_text(json.dumps(base, indent=2), encoding="utf-8")
    prov_path = output_path.with_name(
        output_path.name.replace(".json", "_provenance.json"))
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"  canonical spec : {output_path}")
    print(f"  provenance log : {prov_path}")
    print(f"  contested fields: {len(provenance['votes'])} | overrides: "
          f"{len(provenance['overrides'])}")
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the canonical consensus specification.")
    ap.add_argument("versions", nargs="+", help="Version tags, e.g. v31 v31b v31c")
    ap.add_argument("--overrides", type=Path, default=None)
    ap.add_argument("--output", type=Path,
                    default=RESULTS_DIR / "consensus_spec.json")
    args = ap.parse_args()
    build_consensus(args.versions, args.overrides, args.output)
