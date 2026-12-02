"""The follow-up question on stored conversations (tools/followup_explain_2026_11_16.py). Without a model call:
every stored conversation of round 1 can be continued, the stored messages are sent unchanged, a repair message is left out,
the question names no comparison and no source, and the tool writes only under its own folder."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
F = pytest.importorskip("followup_explain_2026_11_16")
if not (F.PILOT / "outcomes.json").exists():
    pytest.skip("no stored rounds", allow_module_level=True)


def test_round_one_conversations_can_be_continued():
    cs = F.conversations({1})
    assert len(cs) == 56
    for c in cs:
        rec = json.loads((c["dir"] / "record.json").read_text())
        m = F.messages_for(rec)
        assert m[-1] == {"role": "user", "content": F.QUESTION}
        assert m[-2]["role"] == "assistant" and any(b.get("type") == "text" for b in m[-2]["content"])
        assert m[:-1] == rec["messages_after"][:len(m) - 1]          # the stored messages, unchanged and in order
        assert all(not (x["role"] == "user" and isinstance(x["content"], str) and x["content"].startswith("Your reply produced no valid result")) for x in m)


def test_question_wording():
    q = F.QUESTION.lower()
    for word in ("reference", "evaluat", "grade", "compar", "correct", "wrong", "differ", "paper", "kelly", "replic"):
        assert word not in q, word
    assert "do not change the program" in q
    assert not re.search("[–—]", F.QUESTION)


def test_writes_only_under_its_own_folder():
    for c in F.conversations({1}):
        t = F.target(c)
        assert F.OUT in t.parents and "followup_explain_20261116" in str(t)
    src = (ROOT / "tools/followup_explain_2026_11_16.py").read_text()
    assert src.count("write_text") == 1 and "spend" not in src.lower().replace("suspend", "")
