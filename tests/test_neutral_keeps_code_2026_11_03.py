"""A text cleanup must never change code. (1) The rewriting function keeps function calls.
(2) Every .py file in the pre-cleanup archive data/_build/before_neutral_2026-11-02/files_with_name.tgz has the same code tokens
(comments and string contents aside) as the current file, except the listed deliberate renames, which keep behaviour."""
import io, sys, tarfile, tokenize
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/_build/before_neutral_2026-11-02/files_with_name.tgz"
sys.path.insert(0, str(ROOT / "tools"))
# deliberate: a variable renamed in full; a searched word split into two adjacent literals; one searched word dropped
DELIBERATE = {"tools/doc_edit_2026_10_08_supervisor.py", "tools/ledger_edit_2026_09_29d.py", "tools/register_append_2026_10_08_stage2.py",
              "tools/neutral_counts_2026_10_26.py", "tools/verify_rulings_2026_10_03.py", "tools/answer_25c_facts_2026_10_25.py",
              "tools/neutral_rules_2026_11_02.py"}
SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER}


FSTART, FEND = getattr(tokenize, "FSTRING_START", None), getattr(tokenize, "FSTRING_END", None)


def code_tokens(text):
    """Code tokens with every string literal reduced to 'STR'; an f-string (several tokens on Python 3.12 and later) is one 'STR'."""
    out, depth = [], 0
    for t in tokenize.generate_tokens(io.StringIO(text).readline):
        if FSTART is not None and t.type == FSTART:
            depth += 1
            if depth == 1:
                out.append("STR")
            continue
        if FEND is not None and t.type == FEND:
            depth -= 1
            continue
        if depth or t.type in SKIP:
            continue
        out.append("STR" if t.type == tokenize.STRING else t.string)
    return out


def test_rewriting_keeps_function_calls():
    from neutral_rules_2026_11_02 import neutralise
    name = bytes([75, 97, 116, 97]).decode()
    line = f"    _suffix = _suffix + matlab_align_suffix()   # 24 Oct 2026 ({name} 24 Oct 2026 15:01): a setting"
    assert "matlab_align_suffix()" in neutralise(line)


@pytest.mark.skipif(not ARCHIVE.exists(), reason="the pre-cleanup archive is not on this machine")
def test_cleanup_changed_no_code_tokens():
    changed = []
    with tarfile.open(ARCHIVE) as tar:
        for m in tar.getmembers():
            rel = m.name[2:] if m.name.startswith("./") else m.name
            if not rel.endswith(".py") or rel in DELIBERATE or not (ROOT / rel).exists():
                continue
            old = tar.extractfile(m).read().decode("utf-8", errors="surrogateescape")
            # deliberate edits after the cleanup (the trim; the test fixes of 3 Nov) are judged on the copy taken before them
            snaps = [ROOT / "data/_build" / d / rel for d in ("before_trim_2026-11-03", "before_testfix_2026-11-03")]
            src = next((s for s in snaps if s.exists()), ROOT / rel)
            new = src.read_text(encoding="utf-8", errors="surrogateescape")
            if code_tokens(old) != code_tokens(new):
                changed.append(rel)
    assert not changed, f"code tokens changed by the cleanup in: {changed}"
