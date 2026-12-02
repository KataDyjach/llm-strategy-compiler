"""
Table-note association: footnote chunks ride with their table.

Table notes carry defining detail the table body does not — in KPP the
sample date range and the OOS-start rule are stated in a table note — and
without it retrieval can surface a table without the note that answers the
query. Association happens at retrieval time inside
build_caption_index: the note chunks keep their own indices (citable as
evidence), the chunk cache is untouched, and the behaviour is switchable
(`include_notes=False`, surfaced as --no-table-notes) so the ablation
condition is the same code path with a flag.
"""

from __future__ import annotations

from llm_pipeline.stage1_extraction.chunking import Chunk
from llm_pipeline.stage1_extraction.retrieval import build_caption_index


def cap(i, text="Table I: Results", section="Results"):
    return Chunk(text=text, chunk_type="caption", index=i, section=section)


def tab(i, section="Results"):
    return Chunk(text=f"| row {i} |", chunk_type="table", index=i,
                 section=section, doc_item_type="table")


def note(i, text="Note: sample is January 1999 through December 2020.",
         section="Results"):
    return Chunk(text=text, chunk_type="footnote", index=i, section=section,
                 doc_item_type="footnote")


def prose(i, section="Results"):
    return Chunk(text="Ordinary paragraph.", chunk_type="text", index=i,
                 section=section, doc_item_type="text")


class TestNoteAttachment:

    def test_trailing_note_joins_the_table_body(self):
        chunks = [cap(0), tab(1), tab(2), note(3), prose(4)]
        idx = build_caption_index(chunks)
        assert [c.index for c in idx[0]] == [1, 2, 3]

    def test_note_keeps_its_own_index_and_type(self):
        # Attachment must not rewrite the chunk: the note stays citable as
        # itself. This is the property that makes retrieval-time association
        # preferable to a parse-time merge.
        chunks = [cap(0), tab(1), note(2)]
        idx = build_caption_index(chunks)
        attached = idx[0][-1]
        assert attached.index == 2
        assert attached.chunk_type == "footnote"

    def test_multiple_consecutive_notes_all_attach(self):
        chunks = [cap(0), tab(1), note(2), note(3), prose(4)]
        idx = build_caption_index(chunks)
        assert [c.index for c in idx[0]] == [1, 2, 3]

    def test_note_run_is_capped(self):
        chunks = [cap(0), tab(1)] + [note(2 + i) for i in range(6)]
        idx = build_caption_index(chunks, max_notes=3)
        assert len(idx[0]) == 1 + 3

    def test_prose_between_table_and_note_breaks_the_association(self):
        # A footnote after intervening prose belongs to the page or section,
        # not to the table; attaching it would inject unrelated text whenever
        # the table is retrieved.
        chunks = [cap(0), tab(1), prose(2), note(3)]
        idx = build_caption_index(chunks)
        assert [c.index for c in idx[0]] == [1]

    def test_next_caption_ends_the_association(self):
        chunks = [cap(0), tab(1), cap(2, "Table II: More"), tab(3), note(4)]
        idx = build_caption_index(chunks)
        assert [c.index for c in idx[0]] == [1]
        assert [c.index for c in idx[2]] == [3, 4]

    def test_section_change_ends_the_association(self):
        chunks = [cap(0), tab(1), note(2, section="Appendix")]
        idx = build_caption_index(chunks)
        assert [c.index for c in idx[0]] == [1]


class TestPreTableNoteAnchor:
    """
    The anchor shape KPP's notes actually take, measured on the real cache.

    Docling delivers the paper's table notes not as captions or footnotes but
    as ordinary TEXT blocks between the table's own heading and its body
    ("This table presents ... January 1999 through December 2020."). The
    anchor rule admits a text chunk immediately followed by table chunks in
    the same section; on the KPP cache this attaches 12 genuine notes and
    nothing else.
    """

    def test_text_chunk_before_table_in_same_section_anchors_the_table(self):
        chunks = [
            prose(0, section="III. Results"),
            Chunk(text="This table presents out-of-sample results. The first "
                       "OOS observation is 36 months after the sample start.",
                  chunk_type="text", index=1, doc_item_type="text",
                  section="IPCA OOS Performance"),
            tab(2, section="IPCA OOS Performance"),
            tab(3, section="IPCA OOS Performance"),
        ]
        idx = build_caption_index(chunks)
        assert 1 in idx, "the pre-table note did not become an anchor"
        assert [c.index for c in idx[1]] == [2, 3]

    def test_running_prose_in_a_different_section_does_not_anchor(self):
        # The false-positive guard: prose ahead of a table carries the
        # enclosing section's heading, a note carries the table's own.
        chunks = [
            prose(0, section="III. Results"),
            tab(1, section="IPCA OOS Performance"),
        ]
        idx = build_caption_index(chunks)
        assert 0 not in idx

    def test_text_anchor_requires_a_section_label(self):
        chunks = [
            Chunk(text="note-like text", chunk_type="text", index=0,
                  doc_item_type="text", section=""),
            tab(1, section=""),
        ]
        idx = build_caption_index(chunks)
        assert 0 not in idx

    def test_flag_off_removes_text_anchors_but_keeps_captions(self):
        chunks = [
            cap(0), tab(1),
            Chunk(text="This table presents things.", chunk_type="text",
                  index=2, doc_item_type="text", section="T2"),
            tab(3, section="T2"),
        ]
        on = build_caption_index(chunks, include_notes=True)
        off = build_caption_index(chunks, include_notes=False)
        assert 2 in on and 2 not in off
        assert 0 in on and 0 in off


class TestAblationFlag:

    def test_include_notes_false_reproduces_the_old_index(self):
        chunks = [cap(0), tab(1), tab(2), note(3)]
        with_notes = build_caption_index(chunks, include_notes=True)
        without = build_caption_index(chunks, include_notes=False)
        assert [c.index for c in without[0]] == [1, 2]
        assert [c.index for c in with_notes[0]] == [1, 2, 3]

    def test_flag_changes_nothing_when_no_notes_exist(self):
        chunks = [cap(0), tab(1), tab(2), prose(3)]
        a = build_caption_index(chunks, include_notes=True)
        b = build_caption_index(chunks, include_notes=False)
        assert {k: [c.index for c in v] for k, v in a.items()} == \
            {k: [c.index for c in v] for k, v in b.items()}
