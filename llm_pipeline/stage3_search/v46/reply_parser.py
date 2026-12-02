"""Extract one unambiguous JSON answer from a Stage 3 model reply.

The original plain JSON value or a value in Markdown/prose is accepted. A range
such as [1, 8] in prose is not an opening proposal. Repeated identical answers
count once. Conflicting answers, malformed delimiters and damaged JSON wrappers
are rejected. Never search inside a value for an alternative submission.

Opening positions are graded individually once the outer array parses.
An object with a repeated key or a nonfinite number has no usable value. In a
batch only its own position becomes invalid. The archived reply retains the text.
"""
from dataclasses import dataclass
import json
import math
import re


@dataclass(frozen=True)
class Parsed:
    value: object
    extraction: str | None
    status: str


_INVALID = object()
_PROSE_LABEL = re.compile(r"\[[A-Za-z][\w .:/-]*\]")
_FENCE = re.compile(r"```[^\n`]*\n(.*?)```", re.S)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            return _INVALID
        result[key] = value
    return result


def _finite_float(token):
    number = float(token)
    return number if math.isfinite(number) else _INVALID


_DECODER = json.JSONDecoder(object_pairs_hook=_object, parse_float=_finite_float,
                            parse_constant=lambda token: _INVALID)


def _contains_invalid(value):
    if isinstance(value, dict):
        return any(_contains_invalid(v) for v in value.values())
    if isinstance(value, list):
        return any(_contains_invalid(item) for item in value)
    return value is _INVALID


def _answer(value, shape, extraction):
    if shape == "object" and isinstance(value, dict):
        if _contains_invalid(value):
            return Parsed(None, None, "malformed")
        return Parsed(value, extraction, "ok")
    if shape == "array" and isinstance(value, list):
        items = [None if _contains_invalid(item) else item for item in value]
        return Parsed(items, extraction, "ok")
    return Parsed(None, None, "malformed" if value is _INVALID else "wrong_shape")


def _wrapped(text, shape):
    fences = [match.span(1) for match in _FENCE.finditer(text)]
    answers = {}
    other_shape = False
    index = 0
    while index < len(text):
        ch = text[index]
        if ch in "]}":
            return Parsed(None, None, "malformed")
        if ch not in '[{"':
            index += 1
            continue
        # The decoder consumes each whole outer value, including quoted strings.
        # If that fails, moving to its next inner brace could invent a proposal.
        try:
            value, end = _DECODER.raw_decode(text, index)
        except json.JSONDecodeError:
            label = _PROSE_LABEL.match(text, index)
            if label:
                index = label.end()
                continue
            raise
        fenced = any(start <= index and end <= stop for start, stop in fences)
        index = end
        if isinstance(value, str):
            if text[index:].lstrip().startswith(":"):
                return Parsed(None, None, "malformed")  # a detached JSON member
            continue
        if value is _INVALID:
            return Parsed(None, None, "malformed")
        if isinstance(value, list) and not fenced and not any(
            isinstance(item, dict) or item is _INVALID for item in value
        ):
            continue  # e.g. a numerical interval mentioned in prose
        parsed = _answer(value, shape, "fence" if fenced else "prose")
        if parsed.status == "wrong_shape":
            other_shape = True
        elif parsed.status != "ok":
            return parsed
        else:
            key = json.dumps(parsed.value, sort_keys=True, allow_nan=False)
            if fenced or key not in answers:
                answers[key] = parsed
    if len(answers) > 1:
        return Parsed(None, None, "competing")
    if answers:
        return next(iter(answers.values()))
    return Parsed(None, None, "wrong_shape" if other_shape else "no_json")


def parse_reply(text, shape):
    """Return the submitted value, extraction method and parse status."""
    if shape not in ("array", "object"):
        raise ValueError("shape must be 'array' or 'object'")
    if not isinstance(text, str) or not text.strip():
        return Parsed(None, None, "empty")
    text = text.strip()
    try:
        try:
            value, end = _DECODER.raw_decode(text)
        except json.JSONDecodeError:
            pass
        else:
            if end == len(text):
                return _answer(value, shape, "plain")
        return _wrapped(text, shape)
    except (ValueError, RecursionError):
        return Parsed(None, None, "malformed")
