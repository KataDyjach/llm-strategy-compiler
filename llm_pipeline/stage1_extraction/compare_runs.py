"""
compare_runs.py — on-demand diff between pipeline extraction runs.

Usage
-----
    python -m llm_pipeline.stage1_extraction.compare_runs v22 v23
    python -m llm_pipeline.stage1_extraction.compare_runs v22 v23 --save
    python -m llm_pipeline.stage1_extraction.compare_runs v36 v36b v36c v36d v36e --save
    python -m llm_pipeline.stage1_extraction.compare_runs v36 v36b v36c --enforced

Two versions  → pairwise field diff (results/stage1/field_diff_vXX_vYY.json).
Three or more → stability report: per-field agreement across all runs, for
                characterising run-to-run variability of identical code under
                hosted-LLM sampling.  Writes results/stage1/field_stability_<tags>.json.

--enforced switches both modes to the post-enforcement specification.

Design
------
Version diffs are computed on demand rather than generated after every run.
The number of distinct pairs over n versions is n(n-1)/2, so persisting every
pairwise diff would accumulate files quadratically while the number actually
read stays small; a utility script is cleaner.

This module is an INSTRUMENT, not a pipeline stage.  Nothing it produces is
consumed by Stage 2, which reads results/stage1/consensus_spec.json.  Its output goes
into the evaluation chapter, which means a defect here does not crash anything:
it puts a wrong number in a results table.  That is why absence is never
rendered as agreement anywhere below, and why the family-identity checks exist.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from llm_pipeline.stage1_extraction.reporting import CONSUMED_FIELDS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "stage1"

#: Metadata keys compared side by side across runs.
_METADATA_KEYS = (
    "model", "retrieval_mode", "n_fields_found", "n_fields_not_found",
    "n_fields_not_stated", "n_characteristics", "n_characteristics_complete",
    "n_reconstruction_blockers", "agentic_iterations_run",
    "total_tokens", "wall_time_seconds",
)

#: Config keys that must be identical across a run family.  A family exists to
#: isolate hosted-LLM sampling, so any difference here means the comparison is
#: measuring something else as well.
_FAMILY_INVARIANT_KEYS = ("pdf", "model", "retrieval_mode", "retrieval_top_k")

#: Environment-manifest keys that must also be identical.  Recorded from v37.
_FAMILY_INVARIANT_ENV_KEYS = ("chunks_cache_sha256", "chunks_cache_version",
                              "git_commit")

#: Top-level spec fields excluded from scoring, each with its reason.
#:
#: These are document metadata, not strategy specification: a punctuation change
#: in a paper title is not extraction instability and must not lower a reported
#: agreement rate.  extraction_notes is free prose that differs between runs by
#: construction.
_TOP_LEVEL_EXCLUDED: frozenset[str] = frozenset({
    "strategy_name",
    "source_paper",
    "extraction_notes",
})

#: Characteristic fields excluded from comparison, each with its reason.
#:
#: Generic iteration with an explicit exclusion set, rather than a whitelist of
#: included fields.  The previous whitelist named four fields and silently
#: omitted scale, derived_from, transformation and formula when v36 added them;
#: three of those four are in the contract's consumed set, so fields the code
#: generator reads were absent from the stability measurement entirely.
#:
#: With the inversion, a schema addition enters the comparison automatically and
#: an omission requires a deliberate entry here.  test_every_characteristic_
#: field_is_compared_or_excluded enforces it.
_CHAR_EXCLUDED: frozenset[str] = frozenset({
    "name",             # the dictionary key itself, not a compared value
    "evidence_snippet", # verbatim quoted text; varies with retrieval ordering
    "confidence",       # an assessment OF the value, not the value
    "encoding_notes",   # free prose by design
})

#: Characteristic leaf fields Stage 2 consumes.  Contract section 2 names the
#: fields of a characteristic rather than the paths of any particular one, so
#: consumption is tested against the leaf.
_CONSUMED_CHAR_LEAVES: frozenset[str] = frozenset({
    "name", "representation", "scale", "scale_type",
    "lookback_months", "lag_months",
    "transformation", "derived_from", "formula",
})

_SPEC_SECTIONS = (
    "data_specification",
    "estimation_specification",
    "return_construction_specification",
    "portfolio_construction_specification",
    "evaluation_specification",
)

# Punctuation treated as cosmetic in characteristic names.  Operators are
# deliberately absent; see _normalise_char_name.
_PUNCT_RE = re.compile(r"[.,;:'\"()\[\]{}]")
_WS_RE = re.compile(r"\s+")
_CHAR_PATH_RE = re.compile(r"^characteristic\[(.*)\]\.(.+)$")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _load_spec(version: str, enforced: bool = False) -> dict:
    """
    Load a run's specification.

    enforced=False reads what the model committed.  enforced=True reads it after
    the two-condition rule has nulled unsupported values.

    Both figures must be reported.  Raw alone understates the pipeline, since it
    counts noise the correction layer removes before anything downstream sees
    it.  Enforced alone overstates it: nulling a field in two runs makes those
    runs AGREE, so enforcement mechanically raises the agreement rate, and
    quoting only that number means quoting one your own machinery produced.  The
    gap between them is the quantitative evidence that enforcement does work.
    """
    name = (f"strategy_spec_{version}_enforced.json" if enforced
            else f"strategy_spec_{version}.json")
    path = RESULTS_DIR / name
    if not path.exists():
        sys.exit(f"[ERROR] {name} not found in {RESULTS_DIR}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_assessment(version: str) -> dict | None:
    """
    Field assessments for a run, or None if the extraction result is absent.

    None means UNAVAILABLE, not unchanged.  Callers must render the difference:
    confidence columns that vanish silently would read identically to
    "confidence did not change".
    """
    path = RESULTS_DIR / f"extraction_result_{version}.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("field_assessment", {})
    return None


def _load_config(version: str) -> dict:
    """Config snapshot for a run, or {} if absent."""
    path = RESULTS_DIR / f"config_{version}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Flattening
# ---------------------------------------------------------------------------

def _normalise_char_name(name: str) -> str:
    """
    Canonical key for aligning the same characteristic across runs.

    Deterministic and lexical only.  No semantic or embedding-based matching:
    that would make the comparison instrument itself stochastic, and a wrong
    match would be unfalsifiable, silently merging two different signals into
    one agreement count.

    Normalises only what is unambiguously cosmetic: case, separator punctuation,
    and whitespace.  Operators are PRESERVED, because '/', '-', '*' and '^'
    carry meaning in characteristic names: collapsing 'Spread/Duration' and
    'Spread-Duration' would merge a ratio with a difference.  A false match is
    worse than a false non-match, since a non-match surfaces as an unmatched
    name a reader can inspect while a match disappears into the score.
    """
    s = _PUNCT_RE.sub(" ", name.casefold())
    return _WS_RE.sub(" ", s).strip()


def _flatten_spec(spec: dict, align_names: bool = True) -> dict[str, object]:
    """
    Flatten a StrategySpec dict to {field_path: value}.

    Sections are iterated generically, so schema additions enter the comparison
    without code changes.  Characteristics are too, with _CHAR_EXCLUDED naming
    what is deliberately left out.

    align_names controls whether characteristic keys use the normalised name.
    With it on, a cosmetic rename ('Mom. 6m' versus 'Mom 6m') does not make
    every field of that characteristic appear absent from one run.  That matters
    beyond tidiness: absent fields are reported separately from unstable ones,
    so a rename would otherwise both hide the instability and inflate the score.
    """
    flat: dict[str, object] = {}

    for sec in _SPEC_SECTIONS:
        sec_dict = spec.get(sec, {}) or {}
        for k, v in sec_dict.items():
            flat[f"{sec}.{k}"] = v

    chars = (spec.get("characteristic_specification") or {}).get("characteristics", [])
    for c in chars:
        raw_name = c.get("name", "?")
        key_name = _normalise_char_name(raw_name) if align_names else raw_name
        for k, v in c.items():
            if k in _CHAR_EXCLUDED:
                continue
            flat[f"characteristic[{key_name}].{k}"] = v

    for k in ("strategy_name", "source_paper", "extraction_notes"):
        if k not in _TOP_LEVEL_EXCLUDED:
            flat[k] = spec.get(k)

    return flat


def _char_names(spec: dict) -> list[str]:
    """Raw characteristic names, in document order."""
    chars = (spec.get("characteristic_specification") or {}).get("characteristics", [])
    return [c.get("name", "?") for c in chars]


def _name_alignments(specs: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """
    Characteristic names grouped across runs by normalised key.

    Returns (aligned_by_normalisation, unmatched).

    aligned_by_normalisation lists groups whose raw names differ but whose
    normalised keys agree.  Every such group is reported so a reader confirms
    the alignment: the tool proposes, it does not decide.

    unmatched lists normalised keys absent from at least one run.  These are
    genuine identity differences ('Momentum' versus 'Return momentum') that
    lexical normalisation cannot and should not resolve; they are surfaced
    rather than absorbed, and are settled downstream by the consensus vote with
    its margin recorded, or empirically by the Stage 3 reference comparison.
    """
    versions = list(specs)
    groups: dict[str, dict[str, str]] = {}
    for v in versions:
        for raw in _char_names(specs[v]):
            groups.setdefault(_normalise_char_name(raw), {})[v] = raw

    aligned, unmatched = [], []
    for key, per_version in sorted(groups.items()):
        if len(per_version) < len(versions):
            unmatched.append({
                "normalised": key,
                "present_in": sorted(per_version),
                "absent_from": sorted(set(versions) - set(per_version)),
                "raw_names": per_version,
            })
        elif len(set(per_version.values())) > 1:
            aligned.append({"normalised": key, "raw_names": per_version})
    return aligned, unmatched


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------

def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """
    Wilson score interval for a binomial proportion.

    Preferred over the normal approximation p +/- z*sqrt(p(1-p)/n) for this
    application, for three reasons that all bind here:

      1. The normal approximation has zero width at p = 1.  A family in which
         every field is stable would report an interval of [1.0, 1.0], asserting
         certainty from a finite sample.  The Wilson interval remains bounded
         away from 1, which is the honest statement.
      2. It cannot fall outside [0, 1].  The normal approximation routinely
         produces bounds above 1 or below 0 for proportions near the extremes,
         which is where agreement rates sit.
      3. It behaves at small n.  Five or nine runs is a small sample, and the
         normal approximation is unreliable below roughly thirty trials.

    The interval quantifies sampling uncertainty in the agreement rate only.  It
    says nothing about systematic error: a field wrong in every run is perfectly
    stable and its interval is correspondingly tight.

    Returns (lower, upper) at the given z (default 1.96, a 95% interval).
    """
    if trials == 0:
        return (0.0, 0.0)
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    margin = (z / denom) * ((p * (1 - p) / trials
                             + z * z / (4 * trials * trials)) ** 0.5)
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _section_of(field_path: str) -> str:
    """Section a flattened path belongs to, for grouped reporting."""
    if field_path.startswith("characteristic["):
        return "characteristics"
    if "." in field_path:
        return field_path.split(".", 1)[0]
    return "top_level"


def _is_consumed(field_path: str) -> bool:
    """
    Whether Stage 2 reads this field.

    A binary defined by consumption, per contract section 2, rather than a
    graded impact label.  A change to a consumed field can break code
    generation; a change to strategy_name cannot.  Because the set is the
    contract's own list, it stays correct as Stage 2's requirements change and
    no judgement is exercised here.

    This deliberately does not attempt to say whether a change is economically
    material.  That is measured, not annotated, and it is measured in Stage 3
    Stage A, which has return data.
    """
    m = _CHAR_PATH_RE.match(field_path)
    if m:
        return m.group(2) in _CONSUMED_CHAR_LEAVES
    return field_path in CONSUMED_FIELDS


# ---------------------------------------------------------------------------
# Family identity
# ---------------------------------------------------------------------------

def family_identity(versions: list[str]) -> dict:
    """
    Verify that a run family differs only in LLM sampling.

    A stability figure attributes run-to-run variation to hosted-LLM sampling.
    That attribution holds only if the runs shared every other input, which
    this function checks rather than leaving it to the operator.  For example,
    a parse of the main paper alone (207 chunks) in place of the paper
    concatenated with its internet appendix (275 chunks) drops the
    characteristic definition tables out of retrieval scope, and nothing else
    in the artifacts would distinguish the two runs.

    Runs whose config predates the environment manifest report None for the
    parse keys and cannot be verified retrospectively.  The report says so
    rather than letting an unverifiable family read as a verified one.
    """
    observed: dict[str, dict] = {}
    for v in versions:
        cfg = _load_config(v)
        env = cfg.get("environment") or {}
        observed[v] = {
            **{k: cfg.get(k) for k in _FAMILY_INVARIANT_KEYS},
            **{k: env.get(k) for k in _FAMILY_INVARIANT_ENV_KEYS},
        }

    divergent: dict[str, dict] = {}
    for key in (*_FAMILY_INVARIANT_KEYS, *_FAMILY_INVARIANT_ENV_KEYS):
        vals = {v: observed[v].get(key) for v in versions}
        known = {x for x in vals.values() if x is not None}
        if len(known) > 1:
            divergent[key] = vals

    parse_hashes = [observed[v].get("chunks_cache_sha256") for v in versions]
    return {
        "family_verified": not divergent,
        "divergent_settings": divergent,
        "parse_verifiable": all(h is not None for h in parse_hashes),
        "n_distinct_parses": len({h for h in parse_hashes if h}),
        "family_size_odd": len(versions) % 2 == 1,
        "per_version": observed,
    }


def _print_family_identity(identity: dict, versions: list[str]) -> None:
    """Print family verification, loudly when the family is invalid."""
    if not identity["family_verified"]:
        print()
        print("  " + "*" * 68)
        print("  *  FAMILY NOT VERIFIED: these runs differ in inputs, not only in")
        print("  *  sampling.  The agreement rate below is NOT a measurement of")
        print("  *  hosted-LLM stability.")
        for key, vals in identity["divergent_settings"].items():
            detail = "  ".join(f"{v}={vals[v]!r}" for v in versions)
            print(f"  *    {key}: {detail}")
        print("  " + "*" * 68)
    elif not identity["parse_verifiable"]:
        print("\n  [NOTE] Chunk parse not verifiable: one or more configs predate the")
        print("         environment manifest.  Family identity is assumed, not checked.")
    else:
        print(f"\n  Family verified  : same pdf, model, retrieval and chunk parse "
              f"({identity['n_distinct_parses']} parse)")

    if not identity["family_size_odd"]:
        print(f"  [NOTE] Even family size ({len(versions)}). Consensus majority vote "
              "can tie; an odd family avoids this.")


# ---------------------------------------------------------------------------
# Per-section aggregation
# ---------------------------------------------------------------------------

def _section_table(
    per_field: dict[str, str],
) -> dict[str, dict[str, int]]:
    """
    Aggregate a {field_path: outcome} mapping by section.

    outcome is one of "stable", "unstable", "missing".  Grouping converts an
    uninformative aggregate into a diagnosis: instability concentrated in one
    section says where to look, which a single rate cannot.
    """
    table: dict[str, dict[str, int]] = {}
    for fp, outcome in per_field.items():
        row = table.setdefault(
            _section_of(fp), {"stable": 0, "unstable": 0, "missing": 0}
        )
        row[outcome] += 1
    return table


def _print_section_table(table: dict[str, dict[str, int]]) -> None:
    print(f"\n  {'SECTION':38} {'scored':>7} {'stable':>7} {'unstab':>7} "
          f"{'missing':>8} {'agree':>8}")
    tot = {"stable": 0, "unstable": 0, "missing": 0}
    for section in sorted(table):
        r = table[section]
        scored = r["stable"] + r["unstable"] + r["missing"]
        agree = (100.0 * r["stable"] / scored) if scored else 0.0
        print(f"  {section:38} {scored:>7} {r['stable']:>7} {r['unstable']:>7} "
              f"{r['missing']:>8} {agree:>7.1f}%")
        for k in tot:
            tot[k] += r[k]
    scored = sum(tot.values())
    agree = (100.0 * tot["stable"] / scored) if scored else 0.0
    print("  " + "-" * 78)
    print(f"  {'TOTAL':38} {scored:>7} {tot['stable']:>7} {tot['unstable']:>7} "
          f"{tot['missing']:>8} {agree:>7.1f}%")


# ---------------------------------------------------------------------------
# Pairwise comparison
# ---------------------------------------------------------------------------

def compare(version_a: str, version_b: str, save: bool = False,
            enforced: bool = False) -> dict:
    spec_a = _load_spec(version_a, enforced)
    spec_b = _load_spec(version_b, enforced)
    assess_a = _load_assessment(version_a)
    assess_b = _load_assessment(version_b)
    assessments_available = assess_a is not None and assess_b is not None

    flat_a = _flatten_spec(spec_a)
    flat_b = _flatten_spec(spec_b)
    all_fields = sorted(set(flat_a) | set(flat_b))

    changed: list[dict] = []
    stable: list[str] = []
    only_in_a: list[str] = []
    only_in_b: list[str] = []
    confidence_drift: list[dict] = []
    per_field_outcome: dict[str, str] = {}

    for fp in all_fields:
        if fp in _TOP_LEVEL_EXCLUDED:
            continue
        in_a, in_b = fp in flat_a, fp in flat_b
        if in_a and not in_b:
            only_in_a.append(fp)
            per_field_outcome[fp] = "missing"
        elif in_b and not in_a:
            only_in_b.append(fp)
            per_field_outcome[fp] = "missing"
        elif flat_a[fp] != flat_b[fp]:
            per_field_outcome[fp] = "unstable"
            entry: dict = {
                "field": fp,
                "consumed_by_stage2": _is_consumed(fp),
                version_a: flat_a[fp],
                version_b: flat_b[fp],
            }
            if assess_a and fp in assess_a:
                entry[f"confidence_{version_a}"] = assess_a[fp].get("confidence")
                entry[f"status_{version_a}"] = assess_a[fp].get("evidence_status")
            if assess_b and fp in assess_b:
                entry[f"confidence_{version_b}"] = assess_b[fp].get("confidence")
                entry[f"status_{version_b}"] = assess_b[fp].get("evidence_status")
            changed.append(entry)
        else:
            stable.append(fp)
            per_field_outcome[fp] = "stable"
            drift = _confidence_drift_entry(
                fp, assess_a, assess_b, version_a, version_b
            )
            if drift:
                confidence_drift.append(drift)

    n_consumed_changed = sum(1 for c in changed if c["consumed_by_stage2"])

    result = {
        "version_a": version_a,
        "version_b": version_b,
        "enforced": enforced,
        "n_fields_compared": len(per_field_outcome),
        "n_changed": len(changed),
        "n_changed_consumed": n_consumed_changed,
        "n_stable": len(stable),
        "n_only_in_a": len(only_in_a),
        "n_only_in_b": len(only_in_b),
        "assessments_available": assessments_available,
        "n_confidence_drift": len(confidence_drift),
        "changed": changed,
        "confidence_drift": confidence_drift,
        "only_in_a": only_in_a,
        "only_in_b": only_in_b,
        "by_section": _section_table(per_field_outcome),
    }

    _print_compare(result, version_a, version_b, spec_a, spec_b,
                   per_field_outcome, enforced)

    if save:
        stem = "field_diff_enforced" if enforced else "field_diff"
        out_path = RESULTS_DIR / f"{stem}_{version_a}_{version_b}.json"
        out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"  Diff saved to: {out_path}")

    return result


def _confidence_drift_entry(field_path, assess_a, assess_b, va, vb) -> dict | None:
    """
    Detect a value-stable field whose evidence changed.

    The cleanest isolation available: an unchanged value means extraction was
    unaffected, so a changed confidence, status or cited source type can only
    come from retrieval or attribution.  Such fields are classified stable, and
    stable fields are otherwise never printed.

    Direction is recorded because it carries the sign of the result: confidence
    falling on an unchanged value is a regression signal, rising is an
    improvement signal.
    """
    if not assess_a or not assess_b:
        return None
    a, b = assess_a.get(field_path), assess_b.get(field_path)
    if not a or not b:
        return None

    _ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    ca, cb = a.get("confidence"), b.get("confidence")
    sa, sb = a.get("evidence_status"), b.get("evidence_status")
    if ca == cb and sa == sb:
        return None

    direction = "unchanged"
    if ca != cb and ca in _ORDER and cb in _ORDER:
        direction = "improved" if _ORDER[cb] > _ORDER[ca] else "degraded"

    return {
        "field": field_path,
        "consumed_by_stage2": _is_consumed(field_path),
        f"confidence_{va}": ca, f"confidence_{vb}": cb,
        f"status_{va}": sa, f"status_{vb}": sb,
        "direction": direction,
    }


def _print_compare(result, version_a, version_b, spec_a, spec_b,
                   per_field_outcome, enforced) -> None:
    label = " (enforced specs)" if enforced else ""
    print(f"\n{'='*72}")
    print(f"  Field diff: {version_a}  ->  {version_b}{label}")
    print(f"{'='*72}")
    print(f"  Fields compared : {result['n_fields_compared']}")
    print(f"  Changed         : {result['n_changed']} "
          f"({result['n_changed_consumed']} consumed by Stage 2)")
    print(f"  Stable          : {result['n_stable']}")
    if result["only_in_a"]:
        print(f"  Only in {version_a:8}: {result['n_only_in_a']}")
    if result["only_in_b"]:
        print(f"  Only in {version_b:8}: {result['n_only_in_b']}")

    if result["changed"]:
        print("\n  CHANGED FIELDS:")
        for c in result["changed"]:
            fp = c["field"]
            va, vb = c[version_a], c[version_b]
            tag = ("[NEW]" if va is None and vb is not None
                   else "[LOST]" if va is not None and vb is None
                   else "[MOD]")
            mark = " *consumed*" if c["consumed_by_stage2"] else ""
            print(f"    {tag} {fp}{mark}")
            print(f"         {version_a}: {va!r}")
            print(f"         {version_b}: {vb!r}")
            ca = c.get(f"confidence_{version_a}", "n/a")
            cb = c.get(f"confidence_{version_b}", "n/a")
            if ca != "n/a" or cb != "n/a":
                print(f"         conf:   {version_a}={ca}  {version_b}={cb}")
    else:
        print("\n  No field changes detected.")

    # Value-stable, evidence-changed fields.
    if not result["assessments_available"]:
        print("\n  CONFIDENCE DRIFT: unavailable "
              "(extraction_result missing for one or both runs)")
    elif result["confidence_drift"]:
        print(f"\n  CONFIDENCE DRIFT ({result['n_confidence_drift']} field(s) "
              "with unchanged value but changed evidence):")
        for d in result["confidence_drift"]:
            mark = " *consumed*" if d["consumed_by_stage2"] else ""
            print(f"    [{d['direction'].upper()}] {d['field']}{mark}")
            print(f"         conf:   {version_a}={d[f'confidence_{version_a}']}  "
                  f"{version_b}={d[f'confidence_{version_b}']}")
            print(f"         status: {version_a}={d[f'status_{version_a}']}  "
                  f"{version_b}={d[f'status_{version_b}']}")
    else:
        print("\n  CONFIDENCE DRIFT: none")

    _print_section_table(_section_table(per_field_outcome))

    n_a = len(_char_names(spec_a))
    n_b = len(_char_names(spec_b))
    if n_a != n_b:
        print(f"\n  Characteristic count: {version_a}={n_a}  {version_b}={n_b}")

    _print_metadata([version_a, version_b])
    print()


# ---------------------------------------------------------------------------
# N-way stability
# ---------------------------------------------------------------------------

def stability(versions: list[str], save: bool = False,
              enforced: bool = False) -> dict:
    """
    N-way stability report across runs of identical code.

    A field is stable when its committed value is identical in every run.

    TWO agreement rates are reported and both belong in any write-up.

      agreement_rate           over fields present in EVERY run
      agreement_rate_inclusive counting fields absent from some runs as
                               disagreement

    The first alone is biased upward, and biased in the favourable direction: a
    field present in some runs and absent from others is the strongest evidence
    of instability available, so excluding it from the denominator means the
    metric discards its own worst cases.  The worse a family behaves
    structurally, the fewer fields are scored, and the higher the rate.

    The gap between the two is itself a result.  Value-level instability means
    the field exists everywhere with differing values, which is sampling noise.
    Structural instability means the runs disagree about what the objects are,
    which is a different fault with a different repair, and which breaks
    consensus because a field present in three of five runs has at best a thin
    majority.
    """
    specs = {v: _load_spec(v, enforced) for v in versions}
    flats = {v: _flatten_spec(specs[v]) for v in versions}
    assessments = {v: _load_assessment(v) for v in versions}
    assessments_available = all(a is not None for a in assessments.values())

    identity = family_identity(versions)
    aligned_names, unmatched_names = _name_alignments(specs)

    all_fields = sorted(set().union(*flats.values()))

    stable: list[str] = []
    unstable: list[dict] = []
    missing_somewhere: list[dict] = []
    per_field_outcome: dict[str, str] = {}

    for fp in all_fields:
        if fp in _TOP_LEVEL_EXCLUDED:
            continue
        present = [v for v in versions if fp in flats[v]]
        if len(present) < len(versions):
            per_field_outcome[fp] = "missing"
            missing_somewhere.append({
                "field": fp,
                "consumed_by_stage2": _is_consumed(fp),
                "present_in": present,
                "absent_from": [v for v in versions if v not in present],
            })
            continue
        values = [flats[v][fp] for v in versions]
        if all(val == values[0] for val in values[1:]):
            stable.append(fp)
            per_field_outcome[fp] = "stable"
        else:
            per_field_outcome[fp] = "unstable"
            unstable.append({
                "field": fp,
                "consumed_by_stage2": _is_consumed(fp),
                "values": {v: flats[v][fp] for v in versions},
                "status": {
                    v: ((assessments[v] or {}).get(fp, {}) or {})
                       .get("evidence_status", "n/a")
                    for v in versions
                },
            })

    n_common = len(stable) + len(unstable)
    n_all = n_common + len(missing_somewhere)
    agreement = len(stable) / n_common if n_common else 0.0
    agreement_inclusive = len(stable) / n_all if n_all else 0.0

    n_unstable_consumed = sum(1 for e in unstable if e["consumed_by_stage2"])
    n_missing_consumed = sum(1 for e in missing_somewhere if e["consumed_by_stage2"])

    result = {
        "versions": versions,
        "enforced": enforced,
        "family_identity": identity,
        "n_fields_scored": n_common,
        "n_fields_total": n_all,
        "n_stable": len(stable),
        "n_unstable": len(unstable),
        "n_missing_somewhere": len(missing_somewhere),
        "n_unstable_consumed": n_unstable_consumed,
        "n_missing_consumed": n_missing_consumed,
        "agreement_rate": round(agreement, 4),
        "agreement_rate_inclusive": round(agreement_inclusive, 4),
        "structural_gap_pp": round(100 * (agreement - agreement_inclusive), 1),
        # Sampling uncertainty in the rates.  A point estimate from five or nine
        # runs invites the question of how precise it is; reporting the interval
        # answers it before it is asked.
        "agreement_ci95": [round(x, 4) for x in
                           wilson_interval(len(stable), n_common)],
        "agreement_inclusive_ci95": [round(x, 4) for x in
                                     wilson_interval(len(stable), n_all)],
        "n_runs": len(versions),
        "excluded_fields": sorted(_TOP_LEVEL_EXCLUDED),
        "assessments_available": assessments_available,
        "characteristic_names_aligned": aligned_names,
        "characteristic_names_unmatched": unmatched_names,
        "missing_somewhere": missing_somewhere,
        "unstable": unstable,
        "stable": stable,
        "by_section": _section_table(per_field_outcome),
    }

    _print_stability(result, versions, per_field_outcome, enforced)

    if save:
        stem = "field_stability_enforced" if enforced else "field_stability"
        out_path = RESULTS_DIR / f"{stem}_{'_'.join(versions)}.json"
        out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"  Stability report saved to: {out_path}")

    return result


def _print_stability(result, versions, per_field_outcome, enforced) -> None:
    label = " (enforced specs)" if enforced else " (raw specs)"
    print(f"\n{'='*72}")
    print(f"  Stability report: {', '.join(versions)}{label}")
    print(f"{'='*72}")

    _print_family_identity(result["family_identity"], versions)

    print(f"\n  Fields present in all runs : {result['n_fields_scored']}")
    print(f"  Fields seen in any run     : {result['n_fields_total']}")
    print(f"  Stable (all agree)         : {result['n_stable']}")
    print(f"  Unstable (values differ)   : {result['n_unstable']} "
          f"({result['n_unstable_consumed']} consumed by Stage 2)")
    print(f"  Missing in some run        : {result['n_missing_somewhere']} "
          f"({result['n_missing_consumed']} consumed by Stage 2)")
    print()
    lo, hi = result["agreement_ci95"]
    ilo, ihi = result["agreement_inclusive_ci95"]
    print(f"  agreement_rate             : {result['agreement_rate']:.1%}"
          f"  [95% CI {lo:.1%}, {hi:.1%}]  (fields present in every run)")
    print(f"  agreement_rate_inclusive   : {result['agreement_rate_inclusive']:.1%}"
          f"  [95% CI {ilo:.1%}, {ihi:.1%}]  (missing = disagreement)")
    print(f"  structural gap             : {result['structural_gap_pp']:.1f}pp"
          "   (instability from fields appearing/disappearing)")

    if result["characteristic_names_aligned"]:
        print("\n  CHARACTERISTIC NAMES ALIGNED BY NORMALISATION "
              "(confirm each is the same signal):")
        for g in result["characteristic_names_aligned"]:
            names = ", ".join(f"{v}={n!r}" for v, n in sorted(g["raw_names"].items()))
            print(f"    {g['normalised']!r}: {names}")

    if result["characteristic_names_unmatched"]:
        print("\n  CHARACTERISTIC NAMES UNMATCHED "
              "(present in some runs only; not resolvable lexically):")
        for g in result["characteristic_names_unmatched"]:
            print(f"    {g['normalised']!r}  present in: {', '.join(g['present_in'])}"
                  f"  absent from: {', '.join(g['absent_from'])}")

    if result["unstable"]:
        print("\n  UNSTABLE FIELDS:")
        for e in result["unstable"]:
            mark = " *consumed*" if e["consumed_by_stage2"] else ""
            print(f"    {e['field']}{mark}")
            for v in versions:
                print(f"        {v}: {e['values'][v]!r}  [{e['status'][v]}]")
    else:
        print("\n  All commonly-present fields identical across runs.")

    if not result["assessments_available"]:
        print("\n  [NOTE] evidence_status shown as n/a where extraction_result "
              "is missing; unavailable, not unchanged.")

    _print_section_table(_section_table(per_field_outcome))
    _print_metadata(versions)
    print()


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def _print_metadata(versions: list[str]) -> None:
    """
    Side-by-side run metadata for whichever runs have it.

    Absent files are named rather than suppressing the section, so "no
    metadata", "metadata identical" and "one file missing" stay distinguishable.
    Absence must never render as agreement.
    """
    metas, missing = {}, []
    for v in versions:
        p = RESULTS_DIR / f"run_metadata_{v}.json"
        if p.exists():
            metas[v] = json.loads(p.read_text(encoding="utf-8"))
        else:
            missing.append(v)

    if not metas:
        print("\n  RUN METADATA: none available for any run.")
        return

    print("\n  RUN METADATA:")
    if missing:
        print(f"    [unavailable for: {', '.join(missing)}]")
    for key in _METADATA_KEYS:
        vals = {v: metas[v].get(key, "n/a") for v in metas}
        drift = "" if len(set(map(str, vals.values()))) <= 1 else "  <-- varies"
        print(f"    {key}: " + "  ".join(f"{v}={vals[v]}" for v in metas) + drift)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=("Compare pipeline runs field by field. "
                     "Two versions: pairwise diff. Three or more: stability report.")
    )
    parser.add_argument("versions", nargs="+",
                        help="Version tags, e.g. 'v35 v36' or 'v36 v36b v36c v36d v36e'")
    parser.add_argument("--save", action="store_true", help="Write output JSON to results/stage1/")
    parser.add_argument("--enforced", action="store_true",
                        help="Compare post-enforcement specs instead of raw specs")
    args = parser.parse_args(argv)

    if len(args.versions) < 2:
        parser.error("need at least two version tags")
    elif len(args.versions) == 2:
        compare(args.versions[0], args.versions[1],
                save=args.save, enforced=args.enforced)
    else:
        stability(args.versions, save=args.save, enforced=args.enforced)


if __name__ == "__main__":
    main()
