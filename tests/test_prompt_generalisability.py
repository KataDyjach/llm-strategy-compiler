"""
Global generalisability guard over every prompt surface.

A paper's own answer (for example "July 2004 to December 2019 -> 2004-07")
embedded in a prompt template is prompt-echo contamination. This test makes the
guarantee permanent and global: no paper-identifying token may appear in ANY
text the model is prompted with.

Scope: PAPER tokens only (names, identifiers, contaminated dates of the
current test-case paper). Domain vocabulary (bond, spread, momentum) is
legitimate in field descriptions; the char pass's own stricter guard
additionally bans domain tokens for its templates, since that pass must
generalise beyond finance-specific phrasing the least.

Surfaces covered:
1. SCoT system + user templates (raw template strings).
2. The focused re-extraction system prompt and a fully-built focused prompt
   exercising every scalar description and the characteristic guidance.
3. The char-pass system/user templates and field lines.
4. Every retrieval query in FIELD_FALLBACK_QUERIES and the char-pass
   definition query shapes.
"""

from __future__ import annotations

import re

from llm_pipeline.stage1_extraction import char_pass as cp
from llm_pipeline.stage1_extraction.prompts import (
    FOCUSED_SYSTEM,
    SCOT_SYSTEM,
    SCOT_USER_TEMPLATE,
    build_focused_prompt,
)
from llm_pipeline.stage1_extraction.queries import FIELD_FALLBACK_QUERIES

from test_char_pass import _char, _minimal_spec

#: Paper-identifying tokens for the current test-case paper. Extend this
#: list when a new paper joins the corpus: its author names and any dates
#: specific to it become forbidden prompt content the moment it is a test
#: case, because a prompt that names the paper cannot measure extraction.
FORBIDDEN = [
    r"\bKPP\b",
    r"\bKelly\b",
    r"\bPalhares\b",
    r"\bPruitt\b",
    r"\bOSBAP\b",
    r"\bTRACE\b",
    r"2004-07",
    r"July 2004",
    r"1999-12",
    r"December of 1999",
    r"kpp_combined",
]


def _violations(text: str, surface: str) -> list[str]:
    return [
        f"paper token {pat!r} in prompt surface {surface!r}"
        for pat in FORBIDDEN
        if re.search(pat, text)
    ]


class TestPromptSurfaces:

    def test_scot_templates_are_clean(self):
        found = (_violations(SCOT_SYSTEM, "SCOT_SYSTEM")
                 + _violations(SCOT_USER_TEMPLATE, "SCOT_USER_TEMPLATE"))
        assert not found, found

    def test_focused_prompt_is_clean_across_all_field_descriptions(self):
        spec = _minimal_spec([
            _char("Mom. 6m", lookback_months=None),
            _char("Some volatility", lookback_months=None),
        ])
        missing = list(FIELD_FALLBACK_QUERIES.keys()) + [
            "lag_months", "characteristic_lookback_months",
        ]
        prompt = build_focused_prompt(missing, "CONTEXT", spec)
        found = (_violations(FOCUSED_SYSTEM, "FOCUSED_SYSTEM")
                 + _violations(prompt, "build_focused_prompt(all fields)"))
        assert not found, found

    def test_char_pass_templates_are_clean(self):
        found = (_violations(cp.CHAR_PASS_SYSTEM, "CHAR_PASS_SYSTEM")
                 + _violations(cp.CHAR_PASS_USER_TEMPLATE, "CHAR_PASS_USER_TEMPLATE")
                 + _violations(" ".join(cp._FIELD_LINES.values()),
                               "char-pass field lines"))
        assert not found, found

    def test_retrieval_queries_are_clean(self):
        found: list[str] = []
        for field, queries in FIELD_FALLBACK_QUERIES.items():
            found += _violations(" ".join(queries),
                                 f"FIELD_FALLBACK_QUERIES[{field}]")
        found += _violations(" ".join(cp._definition_queries("some name")),
                             "char-pass definition queries")
        assert not found, found
