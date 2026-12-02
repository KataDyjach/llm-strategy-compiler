"""
Guards the citation discipline in the extraction prompt.

A domain claim inside a prompt is not a comment. The model is instructed to act
on it, so a false claim produces the SAME wrong extraction on every run. That
error class is invisible to the two measurements the pipeline already makes:
the consensus vote agrees because all variants share the prompt, and the
stability measurement reports high agreement for the same reason. Consistent
and wrong is indistinguishable from consistent and right unless the claim is
attributed to a source that can be checked.

These tests do not verify that the cited papers say what is claimed, which no
test can do. They verify the weaker, mechanisable property: every bracketed
citation appearing in a prompt string resolves to a full reference in the
module docstring, and the reference is complete enough to look up. That keeps
the claims auditable by a human reader and stops a citation being added, or a
reference removed, without the other following.
"""

from __future__ import annotations

import re

from llm_pipeline.stage1_extraction import prompts

#: An inline citation: an author string then a four-digit year, in brackets.
#: Deliberately narrow. It must not match schema notation such as [str] or a
#: JSON example such as ["a", "b"], which appear throughout the templates.
_CITE_RE = re.compile(r"\[([A-Z][A-Za-z.\-]*(?:[^\][]*?)),?\s*(\d{4})\]")

#: Prompt strings whose domain claims are subject to the discipline.
_PROMPT_SOURCES = {
    "SCOT_SYSTEM": prompts.SCOT_SYSTEM,
    "SCOT_USER_TEMPLATE": prompts.SCOT_USER_TEMPLATE,
    "FOCUSED_SYSTEM": prompts.FOCUSED_SYSTEM,
}


def _inline_citations(text: str) -> set[tuple[str, str]]:
    """(author, year) pairs cited inline, with whitespace normalised."""
    out = set()
    for author, year in _CITE_RE.findall(text):
        out.add((" ".join(author.split()), year))
    return out


def _all_inline_citations() -> set[tuple[str, str]]:
    cites: set[tuple[str, str]] = set()
    for text in _PROMPT_SOURCES.values():
        cites |= _inline_citations(text)
    # The repair prompt is built by a function, so it is generated with a
    # minimal argument set rather than read as a constant.
    cites |= _inline_citations(_repair_prompt_text())
    return cites


def _repair_prompt_text() -> str:
    """
    The focused repair prompt, rendered.

    Built rather than read because its domain claims live inside a function
    body, which a constant scan would miss. Deliberately NOT wrapped in a
    try/skip: a signature change should fail this test loudly, since a skip
    would silently disarm every assertion that depends on it.
    """
    from tests.test_consistency import _make_spec

    return prompts.build_focused_prompt(
        missing_fields=["characteristics"],
        targeted_context="placeholder context",
        spec=_make_spec(),
    )


def test_prompt_contains_domain_claims_with_citations():
    """At least one citation exists. Otherwise the discipline is not in force."""
    cites = _all_inline_citations()
    assert cites, (
        "No inline citation found in any prompt string. Either the domain "
        "claims lost their attributions, or _CITE_RE no longer matches them. "
        "Both are defects."
    )


def test_every_inline_citation_resolves_to_a_reference():
    """
    No dangling citation.

    A bracketed source in a prompt with no corresponding entry cannot be
    checked by a reader, which defeats the purpose of adding it.
    """
    doc = prompts.__doc__ or ""
    unresolved = []
    for author, year in sorted(_all_inline_citations()):
        # The reference block repeats the inline form verbatim as its heading,
        # so the pair should appear together in the docstring.
        surname = author.split()[0].rstrip(",")
        if not (surname in doc and year in doc):
            unresolved.append(f"{author}, {year}")
    assert not unresolved, (
        "Cited in a prompt but absent from the reference block in the module "
        f"docstring: {unresolved}. Add the full reference, or remove the "
        "inline citation."
    )


def test_reference_block_entries_are_complete_enough_to_look_up():
    """
    Each reference names a venue and a year.

    An author and title alone is not resolvable, and an unresolvable reference
    is decoration.
    """
    doc = prompts.__doc__ or ""
    assert "References cited inside the prompt strings" in doc, (
        "The reference block is missing from the module docstring."
    )
    block = doc.split("References cited inside the prompt strings", 1)[1]
    entries = re.findall(r"^  \[([^\]]+)\]$", block, flags=re.MULTILINE)
    assert entries, "The reference block has no entries."
    for entry in entries:
        surname = entry.split()[0].rstrip(",")
        section = block.split(f"[{entry}]", 1)[1].split("\n\n", 1)[0]
        assert "Journal" in section or "." in section, (
            f"Reference [{entry}] names no venue."
        )
        assert re.search(r"\b(19|20)\d{2}\b", section), (
            f"Reference [{entry}] gives no year."
        )
        assert "Cited for:" in section, (
            f"Reference [{entry}] does not say which claim it supports, so a "
            "reader cannot check the claim against the source."
        )
        assert surname


def test_no_reference_is_orphaned():
    """
    Every reference is actually cited.

    An entry no prompt cites is dead weight, and more importantly it suggests a
    claim was edited out of the prompt while its attribution was left behind,
    which would mislead a reader into thinking the surviving text is sourced.
    """
    doc = prompts.__doc__ or ""
    block = doc.split("References cited inside the prompt strings", 1)[1]
    entries = re.findall(r"^  \[([^\]]+)\]$", block, flags=re.MULTILINE)
    cited = {f"{a}, {y}" for a, y in _all_inline_citations()}
    cited_surnames = {c.split()[0].rstrip(",") for c in cited}
    orphans = [e for e in entries if e.split()[0].rstrip(",") not in cited_surnames]
    assert not orphans, (
        f"Listed in the reference block but cited by no prompt: {orphans}."
    )


def test_look_ahead_claim_is_attributed():
    """
    The specific claim that drives the safety default.

    lag_months=0 being inadmissible is the one domain claim in the prompt that
    changes an extracted value rather than merely explaining one, so it is the
    claim most in need of a source.
    """
    combined = "\n".join(_PROMPT_SOURCES.values()) + _repair_prompt_text()
    assert "look-ahead bias" in combined, (
        "The look-ahead justification for lag_months>=1 has been removed."
    )
    for segment in combined.split("look-ahead bias")[1:]:
        window = segment[:120]
        assert _CITE_RE.search(window), (
            "A 'look-ahead bias' claim appears with no citation within 120 "
            f"characters. Context: {window!r}"
        )


def test_schema_instructions_are_not_spuriously_cited():
    """
    Citations mark domain claims, not schema statements.

    If everything were cited the marker would carry no information. This is a
    weak structural check: the count of citations should stay far below the
    number of instruction lines, so the brackets remain a signal.
    """
    combined = "\n".join(_PROMPT_SOURCES.values())
    n_cites = len(_CITE_RE.findall(combined))
    n_lines = len([ln for ln in combined.splitlines() if ln.strip()])
    assert n_cites < n_lines * 0.1, (
        f"{n_cites} citations across {n_lines} instruction lines. If most "
        "instructions carry a citation, the citation no longer distinguishes "
        "a domain claim from a schema statement."
    )
