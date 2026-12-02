"""
char_pass.py — Per-characteristic extraction pass (behind a flag).

Motivation, measured without this pass: the single SCoT extraction committed
formulas for only 4 of 30 characteristics although the definition chunks (Appendix A
prose) WERE retrieved into context.  The failure mode is extraction density,
not retrieval: one prompt asked to commit ~30 definitions at once under-
commits.  This pass runs AFTER the main extraction and the agentic loop:
it takes the characteristic names the pipeline itself extracted, and for
each characteristic still carrying null definition fields it makes ONE
focused LLM call fed only that characteristic's definition passages.

Generalisability: nothing here names any paper.  The loop iterates over the
run-time output of the extraction (whatever names the paper stated); the
prompt template contains placeholders only.  A paper with twelve
characteristics produces twelve focused calls at most.

Merge policy is conservative, matching merge_partial_result: a field is
filled only if it is currently null; an existing extracted value is never
overwritten by this pass.  lag_months is deliberately NOT touched here
(it has no null state — the schema default is 1 — and is already governed
by the agentic loop's momentum-lag targeting).

Ablation: the pass is controlled by --no-char-pass in extract.py, so the
with/without comparison runs on identical code except this one mechanism.
"""

from __future__ import annotations

import json
import textwrap
from typing import Optional

from llm_pipeline.stage1_extraction.chunking import Chunk
from llm_pipeline.stage1_extraction.prompts import (
    MAX_CHUNK_CHARS,
    LLMCallable,
    call_claude,
    extract_json_block,
)
from llm_pipeline.stage1_extraction.provenance import ProvenanceTracker
from llm_pipeline.stage1_extraction.retrieval import (
    TOP_K_PER_QUERY,
    retrieve_chunks,
)
from llm_pipeline.stage1_extraction.schema import StrategySpec


#: Characteristic fields this pass may fill.  Only null values are filled;
#: lag_months and scale are excluded (see module docstring).
CHAR_PASS_TARGET_FIELDS = (
    "description",
    "formula",
    "transformation",
    "lookback_months",
    "encoding_notes",
    "derived_from",
)


CHAR_PASS_SYSTEM = textwrap.dedent("""\
    You are a specialist in quantitative finance strategy extraction.
    A prior extraction pass recovered the LIST of characteristics a paper
    uses, but left definition-level fields empty for one characteristic.
    Your task is to extract ONLY the listed fields for ONE characteristic,
    working only from the retrieved passages provided.

    Rules:
    1. A formula may be committed ONLY from a defining sentence or equation
       in the passages ("X is defined as ...", "X is the ratio of ...",
       an explicit equation). Do not construct a formula from the
       characteristic's NAME or from domain knowledge.
    2. Record the definition compactly in the paper's own notation.
    3. If the passages do not state a field, commit null for it.
    4. derived_from entries must be names from the provided characteristics
       list, verbatim.
""")


CHAR_PASS_USER_TEMPLATE = textwrap.dedent("""\
    ## Characteristic under focused extraction
    Name (verbatim from the paper): {name}
    Fields already extracted (do NOT change these): {known}

    ## All characteristic names in this strategy (for derived_from matching)
    {all_names}

    ## Retrieved passages
    {context}

    ---

    Extract ONLY the following currently-empty fields for "{name}":
    {target_lines}

    Respond with a single ```json block:

    ```json
    {{
      "name": "{name}",
    {output_skeleton},
      "citations": {{"characteristic[{name}].<field>": [<chunk ids used>]}}
    }}
    ```

    Commit null for any field the passages do not state. Cite the chunk id(s)
    that support each non-null value.
""")


_FIELD_LINES = {
    "description": (
        '- description (str): the defining sentence for this quantity as the '
        'passages state it, verbatim or near-verbatim (what it measures, in '
        'what units). Null if no defining sentence appears in the passages.'
    ),
    "formula": (
        '- formula (str): the mathematical definition as the paper states it, '
        'compact, in the paper\'s own notation. Null if no defining sentence '
        'or equation appears in the passages.'
    ),
    "transformation": (
        '- transformation (str): a SHORT lowercase label for a stated '
        'functional transform (log, rank, difference, industry adjustment, '
        'orthogonalisation). Null if used in raw form or not stated.'
    ),
    "lookback_months": (
        '- lookback_months (int): window length in months used to compute the '
        'characteristic, only if explicitly stated. Do not convert a data '
        'FREQUENCY (quarterly, annual) into a window. Null if not stated.'
    ),
    "encoding_notes": (
        '- encoding_notes (str): free-text encoding detail beyond the '
        'representation (e.g. an ordinal scale definition). Null if none.'
    ),
    "derived_from": (
        '- derived_from (list[str]): component characteristics this one is '
        'constructed from (interactions, transforms of another listed '
        'characteristic), names verbatim from the provided list. Null for '
        'primitive characteristics.'
    ),
}


def build_char_pass_prompt(
    name: str,
    known: dict,
    targets: list[str],
    all_names: list[str],
    context: str,
) -> str:
    """Build the focused user prompt for one characteristic."""
    target_lines = "\n".join(_FIELD_LINES[t] for t in targets)
    skeleton = ",\n".join(f'  "{t}": <value or null>' for t in targets)
    return CHAR_PASS_USER_TEMPLATE.format(
        name=name,
        known=json.dumps(known, default=str),
        all_names=", ".join(all_names),
        context=context,
        target_lines=target_lines,
        output_skeleton=skeleton,
    )


def _definition_queries(name: str) -> list[str]:
    """
    BM25 query shapes for a characteristic's defining sentence.

    The shapes are function-word skeletons of how ANY quantitative paper
    states a definition ("X is defined as", "X is the ratio of A to B",
    window phrasing), with the run-time extracted name substituted in.
    Nothing paper-specific: the same shapes apply to any characteristic
    name from any paper.
    """
    n = name.lower()
    return [
        f"{n} is defined as measured computed",
        f"{n} is the divided by minus times ratio",
        f"{n} past months window lookback defined",
    ]


def run_char_pass(
    spec: StrategySpec,
    chunks: list[Chunk],
    bm25,
    dense_index=None,
    model: str = "claude-sonnet-4-6",
    top_k: int = TOP_K_PER_QUERY,
    tracker: Optional[ProvenanceTracker] = None,
    usage_accumulator: Optional[list] = None,
    citations_accumulator: Optional[dict] = None,
    llm: LLMCallable = call_claude,
) -> tuple[StrategySpec, dict]:
    """
    Run the per-characteristic pass over every characteristic that still has
    at least one null field among CHAR_PASS_TARGET_FIELDS.

    Returns (updated_spec, summary) where summary records the calls made and
    every field filled, for run_metadata and the research log.
    """
    summary: dict = {"chars_targeted": 0, "calls": 0, "fields_filled": 0,
                     "changes": [], "parse_errors": 0}

    if bm25 is None:
        print("\n[CHAR PASS] Skipped: BM25 index unavailable "
              "(pass requires keyword retrieval of defining sentences).")
        return spec, summary

    spec_dict = spec.model_dump()
    char_list = spec_dict["characteristic_specification"]["characteristics"]
    all_names = [c["name"] for c in char_list]

    targets_by_char: list[tuple[int, list[str]]] = []
    for i, c in enumerate(char_list):
        # The constant instrument has no definition to chase.
        if (c.get("representation") or "").strip().lower() == "constant":
            continue
        null_targets = [f for f in CHAR_PASS_TARGET_FIELDS if c.get(f) is None]
        if null_targets:
            targets_by_char.append((i, null_targets))

    summary["chars_targeted"] = len(targets_by_char)
    print(f"\n[CHAR PASS] {len(targets_by_char)} characteristic(s) with null "
          f"definition fields; one focused call each.")

    for idx, targets in targets_by_char:
        char = char_list[idx]
        name = char["name"]

        retrieved = retrieve_chunks(
            bm25, chunks, _definition_queries(name), top_k=top_k
        )
        if not retrieved:
            print(f"      {name}: no passages retrieved; skipping.")
            continue

        if tracker is not None:
            tracker.record_field_chunks(
                [f"characteristic[{name}].{t}" for t in targets], retrieved
            )

        context = "\n\n".join(
            f"[chunk {c.index:03d}] [{c.chunk_type.upper()}] §{c.section}\n"
            f"{c.text[:MAX_CHUNK_CHARS]}"
            for c in retrieved
        )
        known = {k: char.get(k) for k in
                 ("representation", "scale", "lag_months", "lookback_months")
                 if char.get(k) is not None}
        prompt = build_char_pass_prompt(name, known, targets, all_names, context)

        try:
            response = llm(
                system=CHAR_PASS_SYSTEM,
                user=prompt,
                model=model,
                max_tokens=2000,
                usage_accumulator=usage_accumulator,
            )
            partial = extract_json_block(response)
            summary["calls"] += 1
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"      {name}: parse error ({exc}); characteristic left unchanged.")
            summary["parse_errors"] += 1
            continue

        # Citations: merged into the run accumulator, never into the spec.
        cits = partial.pop("citations", {}) or {}
        if citations_accumulator is not None and isinstance(cits, dict):
            for fp, ids in cits.items():
                if isinstance(ids, list):
                    citations_accumulator[fp] = ids

        # Conservative merge: fill only fields that are currently null AND
        # were targeted for this characteristic.
        for t in targets:
            value = partial.get(t)
            if value is not None and char.get(t) is None:
                char[t] = value
                summary["fields_filled"] += 1
                summary["changes"].append(
                    {"field": f"characteristic[{name}].{t}", "old": None,
                     "new": value}
                )
                print(f"      {name}: {t} = {value!r}")

    if summary["fields_filled"]:
        note = (f" [Char pass filled {summary['fields_filled']} field(s) "
                f"across {summary['calls']} focused call(s).]")
        spec_dict["extraction_notes"] = (spec_dict.get("extraction_notes") or "") + note

    updated = StrategySpec.model_validate(spec_dict)
    print(f"[CHAR PASS] Done: {summary['fields_filled']} field(s) filled in "
          f"{summary['calls']} call(s); {summary['parse_errors']} parse error(s).")
    return updated, summary
