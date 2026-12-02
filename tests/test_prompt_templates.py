"""
Structural tests for the prompt templates.

These exist because a template is a format string, and a JSON example written
into one with single braces is silently reinterpreted as a placeholder.  The
failure surfaces only when .format is called, which happens at the start of
every real run: v36 added an inline metric example, {"name": str, ...}, and
every run would have raised KeyError before reaching the API.

Nothing about the prompt's CONTENT is asserted here.  These check only that the
templates can be rendered, and that they expose exactly the placeholders their
callers supply.
"""

from __future__ import annotations

import re
import string

import pytest

from llm_pipeline.stage1_extraction import prompts

#: Placeholders each template's caller actually supplies.
_EXPECTED_FIELDS = {
    "SCOT_USER_TEMPLATE": {"source_description", "context"},
}


def _template_names() -> list[str]:
    return [
        n for n in dir(prompts)
        if n.endswith("_TEMPLATE") and isinstance(getattr(prompts, n), str)
    ]


class TestTemplatesRender:

    @pytest.mark.parametrize("name", _template_names())
    def test_placeholders_are_exactly_the_expected_set(self, name):
        """
        A stray single-braced JSON fragment shows up here as an unexpected
        placeholder, before it can raise at run time.
        """
        template = getattr(prompts, name)
        found = {
            field for _, field, _, _ in string.Formatter().parse(template)
            if field is not None
        }
        expected = _EXPECTED_FIELDS.get(name)
        if expected is None:
            pytest.skip(f"no expected placeholder set recorded for {name}")
        assert found == expected, (
            f"{name} placeholders {sorted(found)} != expected {sorted(expected)}. "
            "A JSON example with single braces is read as a placeholder; "
            "double the braces to emit a literal one."
        )

    @pytest.mark.parametrize("name", _template_names())
    def test_template_formats_without_raising(self, name):
        template = getattr(prompts, name)
        expected = _EXPECTED_FIELDS.get(name)
        if expected is None:
            pytest.skip(f"no expected placeholder set recorded for {name}")
        rendered = template.format(**{k: f"<{k}>" for k in expected})
        assert rendered, "rendered template is empty"

    def test_json_examples_survive_rendering(self):
        """
        Doubled braces must still emit a literal single brace, or the model is
        shown a malformed schema example.
        """
        rendered = prompts.SCOT_USER_TEMPLATE.format(
            source_description="x", context="y"
        )
        assert '{"name": str, "metric_type": str?}' in rendered

    def test_no_unescaped_json_object_in_any_template(self):
        """
        Sweep for the general pattern: a single-braced fragment containing a
        quoted key.  Catches the defect in templates that have no recorded
        placeholder set yet.
        """
        pattern = re.compile(r'(?<!\{)\{\s*"')
        offenders = [
            name for name in _template_names()
            if pattern.search(getattr(prompts, name))
        ]
        assert not offenders, (
            f"unescaped JSON object literal in: {offenders}. Double the braces."
        )
