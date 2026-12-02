"""
agentic.py — Agentic repair loop: coverage checking, spec validation and merging,
structured diffs, and run_agentic_loop.

"""

from __future__ import annotations

import json
from typing import Optional

from llm_pipeline.stage1_extraction.schema import (
    AgentTrace,
    RepairIteration,
    StrategySpec,
)
from llm_pipeline.stage1_extraction.consistency import (
    ConsistencyChecker,
    collect_repair_targets,
)
from llm_pipeline.stage1_extraction.queries import (
    _LOOKBACK_REQUIRED_KEYWORDS,
)
from llm_pipeline.stage1_extraction.chunking import (
    Chunk,
)
from llm_pipeline.stage1_extraction.prompts import (
    FOCUSED_SYSTEM,
    MAX_CHUNK_CHARS,
    build_focused_prompt,
    call_claude,
    LLMCallable,
    extract_json_block,
)
from llm_pipeline.stage1_extraction.provenance import (
    ProvenanceTracker,
)
from llm_pipeline.stage1_extraction.retrieval import (
    DenseIndex,
    TOP_K_PER_QUERY,
    _retrieve_for_fields,
    retrieve_chunks,
)


def validate_spec(data: dict) -> StrategySpec:
    """
    Parse and validate a raw dict into a StrategySpec Pydantic model.

    Pydantic raises ValidationError on type violations or missing required
    fields, localising the extraction failure to the schema field level.
    """
    from pydantic import ValidationError
    try:
        return StrategySpec.model_validate(data)
    except ValidationError as exc:
        print("\n[ERROR] Pydantic validation failed:")
        for error in exc.errors():
            loc = " -> ".join(str(x) for x in error["loc"])
            print(f"  {loc}: {error['msg']}")
        raise


def check_coverage(spec: "StrategySpec") -> list[str]:
    """
    Scan the extracted StrategySpec for null or low-confidence fields.

    Returns a list of field tokens that are keys in FIELD_FALLBACK_QUERIES.
    Each token identifies a field group that should be targeted in the
    next fallback iteration.
    """
    missing: list[str] = []

    # Evaluation specification
    if spec.evaluation_specification.oos_start_date is None:
        missing.append("oos_start_date")

    # Estimation specification.  A burn-in exists only where estimation is
    # sequential: an expanding, rolling or recursive scheme must state how much
    # history precedes the first out-of-sample prediction.  A full-sample
    # estimation has no burn-in to find, so chasing the field there would burn a
    # repair iteration searching for text that does not exist.  The test is
    # inverted (skip only on an explicit full-sample label) so that an
    # unrecognised or absent scheme still chases, preserving prior behaviour.
    _est_window = (spec.estimation_specification.estimation_window or "").lower()
    _full_sample = any(
        t in _est_window for t in ("full-sample", "full sample", "in-sample only")
    )
    if spec.estimation_specification.min_training_periods is None and not _full_sample:
        missing.append("min_training_periods")

    # Factor count — the converse of KRule, which checks only that a STATED K
    # is admissible.  A factor-model strategy with K absent is a missing
    # required field, which belongs here rather than in consistency.py: routed
    # through coverage it becomes a retrieval target and the loop goes back to
    # the document, whereas a consistency issue would only be reported.  Gated
    # on the strategy family, with a model_type fallback for runs where the
    # family was not classified, following the hyperparameters pattern below.
    _fam = spec.estimation_specification.strategy_family
    _mt = (spec.estimation_specification.model_type or "").lower()
    _needs_k = (
        _fam == "latent_factor"
        or any(k in _mt for k in ("ipca", "pca", "factor", "pls"))
    )
    if _needs_k and spec.estimation_specification.n_factors_K is None:
        missing.append("n_factors_K")

    # Factor-mean dynamic — the estimator of expected factor returns (for
    # example a constant mean over the training window). Applies only to
    # conditional latent-factor models, so it is gated like n_factors_K:
    # strategy family, with a model-type fallback. A paper can state it in
    # retrieved chunks that never lead to a committed value; targeted chasing
    # is the same treatment as for the characteristic formulas.
    if (
        (_fam == "latent_factor" or "ipca" in _mt)
        and spec.estimation_specification.factor_mean_spec is None
    ):
        missing.append("factor_mean_spec")

    # Ranking signal — the per-asset quantity the sort is performed on, the
    # object connecting the estimation section to portfolio formation. The
    # schema requires a formation_type, so a sort exists by construction;
    # chase whenever the signal itself is unstated, for the same reason as
    # factor_mean_spec above.
    if spec.portfolio_construction_specification.signal_definition is None:
        missing.append("signal_definition")

    # Hyperparameters — chase only for techniques that HAVE them.  Portfolio
    # sorts and ordinary least squares legitimately have none, so flagging the
    # field unconditionally would burn a repair iteration per paper searching
    # for text that does not exist.  Gated on the strategy family, with a
    # model_type fallback for runs where the family was not classified.
    _family = spec.estimation_specification.strategy_family
    _mtype = (spec.estimation_specification.model_type or "").lower()
    _needs_hp = (
        _family in ("machine_learning", "portfolio_optimisation")
        or any(k in _mtype for k in (
            "lasso", "ridge", "elastic", "net", "forest", "boost", "tree",
            "neural", "network", "gradient", "penal",
        ))
    )
    if _needs_hp and spec.estimation_specification.hyperparameters is None:
        missing.append("hyperparameters")

    # Return construction — flag scaling_floor only when the paper actually
    # scales returns: an unscaled strategy legitimately has no floor.  The test
    # is method-agnostic (any stated scaling method other than "none"), because
    # the floor is a property of scaling in general, not of one method; a
    # comparison against a single literal would stop matching whenever enum
    # labels are renamed, silently disabling this check.
    _scaling = spec.return_construction_specification.scaling_method
    if (
        _scaling
        and str(_scaling).strip().lower() not in ("none", "unscaled", "raw")
        and spec.return_construction_specification.scaling_floor is None
    ):
        missing.append("scaling_floor")

    # Portfolio construction
    if spec.portfolio_construction_specification.weighting is None:
        missing.append("weighting")

    # Data specification
    if spec.data_specification.data_source is None:
        missing.append("data_source")
    # Data specification — flag only if not yet extracted
    if spec.data_specification.date_range_start is None:
        missing.append("date_range_start")

    # Characteristic-level fields
    chars = spec.characteristic_specification.characteristics

    # Null lookback windows: only flag characteristics whose names suggest a
    # time-series window is required.  Contemporaneous characteristics (bond
    # age, coupon, spread, etc.) correctly have null lookback and must not
    # trigger repeated fallback iterations.
    null_lookback = [
        c for c in chars
        if c.lookback_months is None
        and c.lag_months != 0
        and any(kw in c.name.lower() for kw in _LOOKBACK_REQUIRED_KEYWORDS)
    ]
    if null_lookback:
        missing.append("characteristic_lookback_months")

    # Momentum characteristics with a suspicious lag value — flag if:
    #   lag=None : not yet extracted at all
    #   lag=0    : contemporaneous (look-ahead bias for any momentum signal)
    #   lag=1    : Pydantic default; paper likely states an explicit skip-month
    #              convention (e.g. "N-M momentum" → lag_months=M)
    # lag=0 is flagged too: an evidence snippet with no lag information can
    # yield lag=0 with HIGH confidence, which flagging lag=1 alone would miss.
    momentum_at_default = [
        c for c in chars
        if any(kw in c.name.lower() for kw in ("mom", "momentum"))
        and c.lag_months in (None, 0, 1)
    ]
    if momentum_at_default:
        missing.append("lag_months")

    return missing


def merge_partial_result(
    spec: "StrategySpec",
    partial: dict,
    missing_fields: list[str],
) -> "StrategySpec":
    """
    Merge a targeted re-extraction result into the existing StrategySpec.

    Only updates fields that were targeted in missing_fields AND where the
    new extracted value is non-null. This is a conservative merge: the
    original spec value is never overwritten with null (the fallback LLM
    call may not retrieve evidence for every field in every iteration).

    Parameters
    ----------
    spec          : The current StrategySpec to update.
    partial       : Raw dict parsed from the focused LLM response.
    missing_fields: Field tokens that were targeted in this iteration.

    Returns
    -------
    Updated and re-validated StrategySpec.
    """
    spec_dict = spec.model_dump()
    updated: list[str] = []

    SCALAR_MAPPING: dict[str, tuple[str, str]] = {
        "oos_start_date":        ("evaluation_specification",        "oos_start_date"),
        "min_training_periods":  ("estimation_specification",        "min_training_periods"),
        "n_factors_K":           ("estimation_specification",        "n_factors_K"),
        "hyperparameters":       ("estimation_specification",        "hyperparameters"),
        "scaling_floor":             ("return_construction_specification","scaling_floor"),
        "weighting":             ("portfolio_construction_specification", "weighting"),
        "data_source":           ("data_specification",              "data_source"),
        "date_range_start":      ("data_specification",              "date_range_start"),
        "factor_mean_spec":      ("estimation_specification",        "factor_mean_spec"),
        "signal_definition":     ("portfolio_construction_specification", "signal_definition"),
    }

    for field, (section, key) in SCALAR_MAPPING.items():
        if field in missing_fields:
            value = partial.get(field)
            if value is not None:
                spec_dict[section][key] = value
                updated.append(f"{section}.{key} = {value!r}")

    # Characteristic-level updates (lag_months, lookback_months)
    if "characteristics" in partial:
        char_list = spec_dict["characteristic_specification"]["characteristics"]
        name_to_idx = {c["name"]: i for i, c in enumerate(char_list)}

        for partial_char in partial.get("characteristics", []):
            name = partial_char.get("name")
            if not name or name not in name_to_idx:
                continue
            idx = name_to_idx[name]
            if partial_char.get("lag_months") is not None:
                old = char_list[idx].get("lag_months")
                char_list[idx]["lag_months"] = partial_char["lag_months"]
                updated.append(
                    f"characteristics[{name!r}].lag_months: {old} → {partial_char['lag_months']}"
                )
            if partial_char.get("lookback_months") is not None:
                old = char_list[idx].get("lookback_months")
                char_list[idx]["lookback_months"] = partial_char["lookback_months"]
                updated.append(
                    f"characteristics[{name!r}].lookback_months: {old} → {partial_char['lookback_months']}"
                )

    if updated:
        for msg in updated:
            print(f"        Updated: {msg}")
    else:
        print("        No new values found — passages did not contain evidence for missing fields.")

    return validate_spec(spec_dict)


def _diff_specs(prev: dict, curr: dict) -> list[str]:
    """
    Return human-readable descriptions of field changes between two spec dicts.

    Used to annotate extraction_notes after each agentic loop merge so the
    final notes reflect both Stage 1a extraction AND any agentic corrections,
    rather than only the initial pass.  Focuses on the fields monitored by
    check_coverage.

    Generalisable: compares standard schema sections; not paper-specific.
    """
    changes: list[str] = []

    # Top-level scalar fields across all spec sections
    # Derived from the specs themselves rather than listed, so a section added
    # to the schema is diffed without a code change here.  The characteristic
    # list is excluded because it is a list of objects, handled separately.
    _sections = sorted(
        {k for k, v in {**prev, **curr}.items()
         if isinstance(v, dict) and k != "characteristic_specification"}
    )
    for sec in _sections:
        prev_sec = (prev.get(sec) or {})
        curr_sec = (curr.get(sec) or {})
        for field in set(list(prev_sec.keys()) + list(curr_sec.keys())):
            pval = prev_sec.get(field)
            cval = curr_sec.get(field)
            if pval != cval and cval is not None:
                changes.append(f"{sec}.{field}: {pval!r} → {cval!r}")

    # Characteristic-level fields
    prev_chars = {
        c["name"]: c
        for c in (prev.get("characteristic_specification") or {}).get("characteristics", [])
    }
    curr_chars = {
        c["name"]: c
        for c in (curr.get("characteristic_specification") or {}).get("characteristics", [])
    }
    for name, pc in prev_chars.items():
        cc = curr_chars.get(name, {})
        for field in ("lookback_months", "lag_months"):
            pval = pc.get(field)
            cval = cc.get(field)
            if pval != cval and cval is not None:
                changes.append(f"char[{name}].{field}: {pval!r} → {cval!r}")

    return changes


def _diff_specs_structured(prev: dict, curr: dict) -> list[dict]:
    """
    Return structured diffs as list of {field, old, new} dicts.

    Companion to _diff_specs; produces machine-readable output for
    RepairIteration.changes rather than human-readable strings.
    Generalises across all standard schema sections and characteristics.
    """
    changes: list[dict] = []

    # Derived from the specs themselves rather than listed, so a section added
    # to the schema is diffed without a code change here.  The characteristic
    # list is excluded because it is a list of objects, handled separately.
    _sections = sorted(
        {k for k, v in {**prev, **curr}.items()
         if isinstance(v, dict) and k != "characteristic_specification"}
    )
    for sec in _sections:
        prev_sec = (prev.get(sec) or {})
        curr_sec = (curr.get(sec) or {})
        for f in set(list(prev_sec.keys()) + list(curr_sec.keys())):
            pval = prev_sec.get(f)
            cval = curr_sec.get(f)
            if pval != cval and cval is not None:
                changes.append({"field": f"{sec}.{f}", "old": pval, "new": cval})

    prev_chars = {
        c["name"]: c
        for c in (prev.get("characteristic_specification") or {}).get("characteristics", [])
    }
    curr_chars = {
        c["name"]: c
        for c in (curr.get("characteristic_specification") or {}).get("characteristics", [])
    }
    for name, pc in prev_chars.items():
        cc = curr_chars.get(name, {})
        for f in ("lookback_months", "lag_months"):
            pval = pc.get(f)
            cval = cc.get(f)
            if pval != cval and cval is not None:
                changes.append({"field": f"characteristic[{name}].{f}", "old": pval, "new": cval})

    return changes


def run_agentic_loop(
    spec: "StrategySpec",
    chunks: list[Chunk],
    bm25,
    dense_index: Optional["DenseIndex"],
    model: str = "claude-sonnet-4-6",
    max_iter: int = 3,
    top_k: int = TOP_K_PER_QUERY,
    tracker: Optional[ProvenanceTracker] = None,
    usage_accumulator: Optional[list] = None,
    citations_accumulator: Optional[dict] = None,
    llm: "LLMCallable" = call_claude,
) -> tuple["StrategySpec", AgentTrace]:
    """
    Agentic RAG coverage loop.

    After the initial extraction, iterates up to max_iter times:
      1. Coverage check: identify null or low-confidence fields.
      2. Targeted retrieval: run field-specific queries against the full
         chunk corpus (hybrid RRF where both indices are available).
      3. Focused re-extraction: call the LLM with a narrow prompt containing
         only the targeted passages and only the missing fields.
      4. Merge: update non-null newly extracted values into the StrategySpec.
      5. Convergence check: stop if no fields were updated or no gaps remain.

    Parameters
    ----------
    spec              : StrategySpec from the initial extraction (Stage 1a).
    chunks            : Parsed chunk list (frozen from Docling cache).
    bm25              : BM25Okapi index (None in dense-only mode).
    dense_index       : DenseIndex (None in bm25-only mode).
    model             : Claude model for focused re-extraction calls.
    max_iter          : Maximum fallback iterations (default 3).
    top_k             : Chunks retrieved per fallback pass.
    tracker           : Optional ProvenanceTracker; records targeted chunks per
                        field token for FieldEvidence construction.
    usage_accumulator : Optional list; token usage dicts appended after each
                        LLM call for run_metadata aggregation.

    Returns
    -------
    (spec, agent_trace) — updated StrategySpec and a structured AgentTrace.
    """
    print(f"\n[AGENTIC] Field-coverage check (max {max_iter} iteration(s))...")
    repair_iterations: list[RepairIteration] = []
    total_repaired = 0
    _checker = ConsistencyChecker()

    for iteration in range(1, max_iter + 1):
        coverage_targets = check_coverage(spec)
        consistency_issues = _checker.run(spec)
        consistency_targets = collect_repair_targets(consistency_issues)
        missing_fields = list(set(coverage_targets) | consistency_targets)

        if not missing_fields:
            print(f"      Iteration {iteration}: all target fields populated and consistent. Loop complete.")
            break

        if consistency_issues:
            codes = [i.code.value for i in consistency_issues]
            print(f"      Iteration {iteration}: gaps detected — {coverage_targets}; "
                  f"consistency issues — {codes}")
        else:
            print(f"      Iteration {iteration}: gaps detected — {coverage_targets}")

        # Targeted retrieval (hybrid RRF by default)
        targeted_chunks = _retrieve_for_fields(
            missing_fields, chunks, bm25, dense_index, top_k=top_k
        )

        # BM25-only supplement for characteristic_lookback_months.
        # Chunk 174 (Appendix A lookback window definitions) is found by BM25 keyword
        # match on the mislabelled section header but consistently falls outside the
        # hybrid RRF top-k cutoff.  Run a separate BM25-only pass with per-characteristic
        # name queries and merge any new chunks before building the focused context.
        if "characteristic_lookback_months" in missing_fields and bm25 is not None:
            null_lb_chars = [
                c for c in spec.characteristic_specification.characteristics
                if c.lookback_months is None
                and c.lag_months != 0
                and any(kw in c.name.lower() for kw in _LOOKBACK_REQUIRED_KEYWORDS)
            ]
            bm25_lb_queries: list[str] = []
            for char in null_lb_chars:
                n = char.name.lower()
                # Standard month-based window phrasing
                bm25_lb_queries.append(
                    f"{n} past months window lookback characteristic measured defined"
                )
                bm25_lb_queries.append(
                    f"{n} over past months periods historical window length"
                )
                # Non-month time-period phrasing (multi-year, calendar-period).
                # Papers often state a window as "five-year" or "two-year" rather
                # than as a month count, so these queries retrieve that language.
                # NOTE: retrieval breadth only — whether the retrieved phrasing is a
                # window LENGTH or merely the data's reporting FREQUENCY is decided
                # by the extraction prompt, which must not convert frequency to a
                # window (see lookback_months guidance in prompts.py).
                bm25_lb_queries.append(
                    f"{n} quarterly annual yearly past period defined computed"
                )
                bm25_lb_queries.append(
                    f"{n} year years quarter period horizon calculated over window"
                )
                # Multi-year / long-horizon phrasing: targets characteristics
                # described with ordinal year counts (e.g. "five-year change in
                # profitability") that contain neither a month count nor a
                # frequency term. Generalisable to any long-horizon signal.
                bm25_lb_queries.append(
                    f"{n} multi-year long horizon historical change past period defined"
                )
            if bm25_lb_queries:
                bm25_supplement = retrieve_chunks(
                    bm25, chunks, bm25_lb_queries, top_k=top_k
                )
                existing_indices = {c.index for c in targeted_chunks}
                added = 0
                for c in bm25_supplement:
                    if c.index not in existing_indices:
                        targeted_chunks.append(c)
                        existing_indices.add(c.index)
                        added += 1
                if added:
                    print(
                        f"      Iteration {iteration}: BM25 lookback supplement "
                        f"added {added} chunk(s) (total: {len(targeted_chunks)})."
                    )

        # Definition-targeted supplement. A single extraction pass can commit
        # formulas for only a few characteristics while Appendix A defines
        # many more; the defining sentences ("Book leverage [is] ... divided
        # by ...") sit in appendix prose chunks that section-level retrieval
        # does not reliably surface for the characteristics section. For each
        # characteristic still carrying no formula, retrieve its defining
        # sentence directly by name. This supplies the passage; whether a
        # formula is committed remains governed by the prompts' rule that
        # formulas come only from defining sentences, so a characteristic
        # with no stated definition stays null.
        if bm25 is not None:
            no_formula_chars = [
                c for c in spec.characteristic_specification.characteristics
                if getattr(c, "formula", None) is None and c.lag_months != 0
            ]
            def_queries: list[str] = []
            for char in no_formula_chars:
                n = char.name.lower()
                def_queries.append(f"{n} is defined as measured computed")
                def_queries.append(f"{n} is the divided by minus times ratio")
            if def_queries:
                def_supplement = retrieve_chunks(
                    bm25, chunks, def_queries, top_k=top_k
                )
                existing_indices = {c.index for c in targeted_chunks}
                def_added = 0
                for c in def_supplement:
                    if c.index not in existing_indices:
                        targeted_chunks.append(c)
                        existing_indices.add(c.index)
                        def_added += 1
                if def_added:
                    print(
                        f"      Iteration {iteration}: definition supplement "
                        f"added {def_added} chunk(s) (total: {len(targeted_chunks)})."
                    )

        if not targeted_chunks:
            print(f"      Iteration {iteration}: no chunks retrieved. Stopping.")
            break
        print(f"      Iteration {iteration}: retrieved {len(targeted_chunks)} targeted chunks.")

        # Record provenance: associate targeted chunks with their field tokens
        if tracker is not None:
            tracker.record_field_chunks(missing_fields, targeted_chunks)

        # Assemble a compact context from the targeted chunks
        targeted_context = "\n\n".join(
            f"[{c.chunk_type.upper()}] §{c.section}\n{c.text[:MAX_CHUNK_CHARS]}"
            for c in targeted_chunks
        )

        # Focused re-extraction
        focused_prompt = build_focused_prompt(missing_fields, targeted_context, spec)
        print(f"      Iteration {iteration}: calling {model} for focused re-extraction...")
        try:
            llm_response = llm(
                system=FOCUSED_SYSTEM,
                user=focused_prompt,
                model=model,
                max_tokens=8000,
                usage_accumulator=usage_accumulator,
            )
            partial = extract_json_block(llm_response)
            # repair responses may carry a citations object; merge it
            # into the run-level accumulator before spec merging (the spec
            # itself never contains citation keys).
            if citations_accumulator is not None:
                for fp, ids in (partial.pop("citations", {}) or {}).items():
                    if isinstance(ids, list):
                        citations_accumulator[fp] = ids
            else:
                partial.pop("citations", None)
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"      Iteration {iteration}: parse error ({exc}). Stopping loop.")
            repair_iterations.append(RepairIteration(
                iteration=iteration,
                fields_targeted=missing_fields,
                chunks_retrieved=len(targeted_chunks),
                changes=[],
            ))
            break

        # Merge result
        prev_json = spec.model_dump_json()
        try:
            spec = merge_partial_result(spec, partial, missing_fields)
        except Exception as exc:
            print(f"      Iteration {iteration}: merge failed ({exc}). Keeping prior spec.")
            repair_iterations.append(RepairIteration(
                iteration=iteration,
                fields_targeted=missing_fields,
                chunks_retrieved=len(targeted_chunks),
                changes=[],
            ))
            break

        # Convergence: stop if nothing changed
        curr_json = spec.model_dump_json()
        structured_changes = _diff_specs_structured(json.loads(prev_json), json.loads(curr_json))
        total_repaired += len(structured_changes)

        # Record this iteration regardless of convergence
        repair_iterations.append(RepairIteration(
            iteration=iteration,
            fields_targeted=missing_fields,
            chunks_retrieved=len(targeted_chunks),
            changes=structured_changes,
        ))

        if curr_json == prev_json:
            print(f"      Iteration {iteration}: no updates after merge. Converged.")
            break

        # Annotate extraction_notes with what changed so the final notes reflect
        # both Stage 1a extraction AND agentic corrections, not only the initial pass.
        # (Use string diffs for the human-readable notes annotation.)
        text_changes = _diff_specs(json.loads(prev_json), json.loads(curr_json))
        if text_changes:
            annotation = (
                f" [Agentic iter {iteration} updated: "
                + "; ".join(text_changes)
                + ".]"
            )
            current_notes = spec.extraction_notes or ""
            spec = spec.model_copy(
                update={"extraction_notes": current_notes + annotation}
            )
            print(f"      Iteration {iteration}: annotated notes with {len(text_changes)} change(s).")

    remaining = check_coverage(spec)
    if remaining:
        print(f"      Remaining gaps after agentic loop: {remaining}")
    else:
        print("      All target fields populated.")

    # Unresolved targets: field tokens the loop pursued in two or more
    # iterations that never yielded a value.  Derived from the trace rather
    # than self-reported, so it cannot be omitted.  Repeated targeting without
    # resolution means either the paper does not state the value, or the
    # schema cannot hold what it does state; the 'UNMAPPED:' notes in
    # extraction_notes distinguish the two.
    _target_counts: dict[str, int] = {}
    _resolved: set[str] = set()
    for it in repair_iterations:
        for tok in it.fields_targeted:
            _target_counts[tok] = _target_counts.get(tok, 0) + 1
        for ch in it.changes:
            fld = ch.get("field", "") if isinstance(ch, dict) else getattr(ch, "field", "")
            _resolved.add(str(fld).split(".")[-1])
            _resolved.add(str(fld))
    unresolved = sorted(
        tok for tok, n in _target_counts.items()
        if n >= 2 and tok not in _resolved
        and not any(tok in r or r.endswith(tok) for r in _resolved)
    )
    if unresolved:
        print(f"      Unresolved after repeated targeting: {unresolved}")
        print("      (paper may not state these, or the schema may not represent them — "
              "check extraction_notes for 'UNMAPPED:' entries)")

    agent_trace = AgentTrace(
        total_iterations=len(repair_iterations),
        total_fields_repaired=total_repaired,
        repair_iterations=repair_iterations,
        unresolved_targets=unresolved,
    )
    return spec, agent_trace
