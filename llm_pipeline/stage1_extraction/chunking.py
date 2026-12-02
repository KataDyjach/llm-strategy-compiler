"""
chunking.py — PDF parsing (Docling), the Chunk dataclass, chunk-cache serialisation,
and chunk post-processing.

"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional



#: Signature of the document-parser port.
#:
#: The pipeline touches Docling in exactly one place (parse_pdf).  Callers that
#: need a parse accept a callable of this type with parse_pdf_cached as the
#: default, rather than importing it directly, so an alternative implementation
#: (a stub in a test, a different parser) can be supplied without changing the
#: core.  Mirrors LLMCallable in prompts.py: the two external dependencies are
#: reached through ports, not through imports.
ParserCallable = Callable[..., "list[Chunk]"]

CACHE_VERSION = "v2"   # Increment when parse_pdf output format changes so


@dataclass
class Chunk:
    text: str
    section: str = ""              # nearest heading above this chunk
    chunk_type: str = "text"       # text | table | equation | caption | footnote
    page: Optional[int] = None
    index: int = 0                 # position in document (for deduplication)
    doc_item_type: Optional[str] = None  # Docling DocItemLabel (e.g. "table", "footnote")
    rrf_score: float = 0.0         # accumulated RRF score; used for context ordering


def _chunks_to_dicts(chunks: list[Chunk]) -> list[dict]:
    """Serialise Chunk list to a plain list of dicts for JSON storage."""
    return [
        {
            "text": c.text,
            "section": c.section,
            "chunk_type": c.chunk_type,
            "page": c.page,
            "index": c.index,
            "doc_item_type": c.doc_item_type,
            # rrf_score is transient (computed per-query); do not persist
        }
        for c in chunks
    ]


def _dicts_to_chunks(dicts: list[dict]) -> list[Chunk]:
    """Deserialise plain dicts back to Chunk objects."""
    return [
        Chunk(
            text=d["text"],
            section=d.get("section", ""),
            chunk_type=d.get("chunk_type", "text"),
            page=d.get("page"),
            index=d["index"],
            doc_item_type=d.get("doc_item_type"),
        )
        for d in dicts
    ]


def _build_chunker():
    """
    Construct Docling's HybridChunker across API versions.

    Docling changed this constructor: earlier releases accept
    (tokenizer: str, max_tokens: int); later ones require a BaseTokenizer
    object carrying its own token limit.  Passing the old form to a new release
    raises TypeError.

    The failure is latent rather than obvious, because parse_pdf only runs on a
    chunk-cache miss: an existing cache masks a broken constructor until the
    next re-parse.

    Tries the current API first, then the legacy signature, then a bare
    constructor.  Each fallback prints what it used, so the parse configuration
    is visible in the run log rather than inferred.
    """
    from docling.chunking import HybridChunker

    model_id = "BAAI/bge-small-en-v1.5"
    max_tokens = 256

    # Current API: an explicit tokenizer object carrying the limit.
    try:
        from docling_core.transforms.chunker.tokenizer.huggingface import (
            HuggingFaceTokenizer,
        )
        from transformers import AutoTokenizer

        tok = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(model_id),
            max_tokens=max_tokens,
        )
        chunker = HybridChunker(tokenizer=tok)
        print(f"      Chunker: HybridChunker(HuggingFaceTokenizer({model_id}), "
              f"max_tokens={max_tokens})")
        return chunker
    except (ImportError, TypeError, AttributeError) as exc:
        print(f"      [NOTE] Tokenizer-object API unavailable ({exc}); "
              "trying the legacy signature.")

    # Legacy API: tokenizer name and max_tokens as keywords.
    try:
        # This branch deliberately calls the OLDER signature, which a current
        # Docling release does not declare, so a type checker is right to
        # object to it. The keywords are therefore assembled as an untyped
        # mapping and unpacked: that states the intent (the call is dynamic
        # because the target signature depends on the installed version) rather
        # than suppressing a specific diagnostic on a specific line, which is
        # brittle because the checker attributes an argument error to the
        # ARGUMENT line while a suppression sits on the CALL line.
        # A rejection is handled by the TypeError branch below.
        legacy_kwargs: dict[str, Any] = {
            "tokenizer": model_id,
            "max_tokens": max_tokens,
        }
        chunker = HybridChunker(**legacy_kwargs)
        print(f"      Chunker: HybridChunker(tokenizer={model_id!r}, "
              f"max_tokens={max_tokens})  [legacy API]")
        return chunker
    except TypeError as exc:
        print(f"      [WARNING] Legacy signature rejected ({exc}); "
              "falling back to HybridChunker defaults. Chunk sizes will NOT "
              "match earlier runs, so provenance is not comparable.")

    return HybridChunker()


def parse_pdf(pdf_path: Path) -> list[Chunk]:
    """
    Parse a PDF with Docling and return a flat list of typed Chunks.

    Docling produces a typed document element sequence with parent-section
    metadata. Each element is classified as paragraph text, table cell,
    equation, or caption; this classification is preserved in Chunk.chunk_type.

    Formula enrichment is enabled via PdfPipelineOptions so equation chunks
    carry LaTeX-encoded text (e.g. "$K = 5$") rather than Unicode plain text.
    Table items are exported as Markdown grids (| col | col |) rather than
    linearised strings, preserving row and column structure for the LLM.

    Caption-targeted retrieval (build_caption_index / retrieve_by_caption)
    gives table chunks priority for characteristic and data specification
    sections, bypassing the RRF ranking that tends to underrank tables
    relative to prose.

    Falls back to a simple pypdf text extraction if Docling is not installed,
    with a clear warning that layout-aware features are unavailable.
    """
    try:
        from docling.document_converter import DocumentConverter
        # HybridChunker is imported inside _build_chunker; importing it here
        # too is how the availability check is performed.
        import docling.chunking  # noqa: F401
    except ImportError:
        print(
            "[WARNING] docling not installed. Falling back to basic text extraction.\n"
            "         Install with: pip install docling\n"
            "         Layout-aware features (table/equation detection, section\n"
            "         metadata) will be unavailable; retrieval quality may be lower."
        )
        return _fallback_parse(pdf_path)

    print(f"[1/5] Parsing PDF with Docling: {pdf_path.name}")

    # Enable formula enrichment so equations are stored as LaTeX rather than
    # Unicode plain text.  Requires docling >= 2.x with docling-ibm-models.
    # Falls back to basic DocumentConverter if the pipeline options API is
    # not available in the installed Docling version.
    try:
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import PdfFormatOption
        from docling.datamodel.base_models import InputFormat

        _pipeline_opts = PdfPipelineOptions()
        _pipeline_opts.do_formula_enrichment = True
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=_pipeline_opts)
            }
        )
        print("      Formula enrichment: ENABLED (LaTeX output for equations).")
    except (ImportError, AttributeError, TypeError) as _fe_err:
        print(
            f"      [WARNING] Formula enrichment unavailable ({_fe_err}). "
            "Equations will be stored as Unicode plain text. "
            "Upgrade docling or check PdfPipelineOptions API."
        )
        converter = DocumentConverter()

    result = converter.convert(str(pdf_path))
    doc = result.document

    chunker = _build_chunker()
    raw_chunks = list(chunker.chunk(doc))

    chunks: list[Chunk] = []
    for i, rc in enumerate(raw_chunks):
        # Extract section heading from chunk metadata if available
        section = ""
        doc_item_type: Optional[str] = None
        if hasattr(rc, "meta") and rc.meta is not None:
            headings = getattr(rc.meta, "headings", None) or []
            if headings:
                section = headings[-1]  # innermost heading

            # Extract Docling element label for the primary doc item in this chunk.
            # DocItemLabel is a str,Enum (values: "table", "text", "caption",
            # "footnote", "formula", "section_header", etc.).
            # This label is used for accurate chunk_type assignment and dynamic
            # table boundary detection in build_caption_index.
            try:
                doc_items = getattr(rc.meta, "doc_items", None) or []
                if doc_items:
                    label = getattr(doc_items[0], "label", None)
                    if label is not None:
                        label_str = str(label)
                        # Handle "DocItemLabel.table" format if present
                        doc_item_type = label_str.split(".")[-1].lower()
            except Exception:
                pass  # graceful fallback: doc_item_type stays None

        # For table items export as Markdown to preserve grid structure.
        # rc.text.strip linearises the table into a single string and loses
        # row/column alignment, making it harder for the LLM to read cell values.
        # export_to_markdown returns a pipe-delimited Markdown table.
        if doc_item_type == "table":
            try:
                doc_items = getattr(rc.meta, "doc_items", None) or []
                if doc_items and hasattr(doc_items[0], "export_to_markdown"):
                    _md = doc_items[0].export_to_markdown()
                    text = _md if _md and _md.strip() else rc.text.strip()
                else:
                    text = rc.text.strip()
            except Exception:
                text = rc.text.strip()
        else:
            text = rc.text.strip()

        # Assign chunk_type: prefer Docling's structural label over heuristics.
        # Docling distinguishes table cells, footnotes, and captions accurately.
        if doc_item_type == "table":
            chunk_type = "table"
        elif doc_item_type == "caption":
            chunk_type = "caption"
        elif doc_item_type == "footnote":
            chunk_type = "footnote"
        elif doc_item_type in ("formula",):
            chunk_type = "equation"
        else:
            chunk_type = _infer_chunk_type(text)  # heuristic fallback

        chunks.append(Chunk(
            text=text,
            section=section,
            chunk_type=chunk_type,
            index=i,
            doc_item_type=doc_item_type,
        ))

    n_captions  = sum(1 for c in chunks if c.chunk_type == "caption")
    n_tables    = sum(1 for c in chunks if c.chunk_type == "table")
    n_footnotes = sum(1 for c in chunks if c.chunk_type == "footnote")
    print(
        f"      {len(chunks)} chunks extracted "
        f"({n_captions} captions, {n_tables} table, {n_footnotes} footnote)."
    )
    if n_footnotes == 0:
        print(
            "      [NOTE] No footnote chunks detected. If the paper embeds transaction-cost "
            "assumptions or data caveats in footnotes, verify that Docling's text layer "
            "has captured them (check raw .txt output for footnote markers)."
        )
    return chunks


def parse_pdf_cached(pdf_path: Path, force_reparse: bool = False) -> list[Chunk]:
    """
    Parse a PDF with Docling, caching the result as a JSON file alongside the PDF.

    The cache exists to pin the chunk sequence for a document, because chunk
    INDICES are the identifiers that every provenance, citation, and attribution
    record refers to.  Any re-parse that shifts indices invalidates comparison
    with earlier run artifacts even when the extracted values are unchanged.

    Two failure modes this guards against:

      1. Wrong source document.  A parse of the main paper alone
         (kelly_palhares_pruitt_2023.pdf, 207 chunks) in place of the
         concatenated paper plus internet appendix (kpp_combined.pdf, 275
         chunks) drops the appendix's characteristic definition tables out of
         retrieval scope entirely.  The two documents are distinguishable only
         by chunk count and cache filename.

      2. Stale cache across a pipeline change.  Enabling formula enrichment
         changes the parse output format without changing the PDF.  The
         CACHE_VERSION constant exists for exactly this: a version mismatch
         triggers an automatic re-parse rather than silently reusing chunks
         produced under different pipeline options.

    NOTE ON NON-DETERMINISM.  The claim that Docling produces different chunk
    counts from identical inputs (263 versus 207 chunks) is withdrawn: the
    207-chunk parse is of a DIFFERENT document (the main paper without the
    appendix).  Docling's pipeline contains stochastic sub-models in
    principle, but no same-input variance in chunk counts has been measured,
    and none is claimed.  The cache is justified by index
    stability and the two failure modes above.

    The cache is a sidecar file at:
        <pdf_path>.chunks.json

    The cached chunk list is keyed to the PDF; if the PDF file is replaced,
    delete the .chunks.json to trigger a fresh parse.  Version mismatches
    (e.g. after enabling formula enrichment) are detected automatically via
    the CACHE_VERSION constant and trigger an automatic re-parse.

    Parameters
    ----------
    pdf_path      : Path to the source PDF.
    force_reparse : If True, ignore any existing cache and re-run Docling.
                    Use this when upgrading the Docling version or changing
                    HybridChunker parameters (max_tokens, tokenizer).

    Returns
    -------
    List of Chunk objects, either freshly parsed or loaded from the cache.
    """
    cache_path = pdf_path.with_suffix(pdf_path.suffix + ".chunks.json")

    if not force_reparse and cache_path.exists():
        with cache_path.open(encoding="utf-8") as f:
            data = json.load(f)
        cached_version = data.get("version", "v1")
        if cached_version == CACHE_VERSION:
            print(f"[1/5] Loading cached parse: {cache_path.name}")
            chunks = _dicts_to_chunks(data["chunks"])
            n_captions  = sum(1 for c in chunks if c.chunk_type == "caption")
            n_tables    = sum(1 for c in chunks if c.chunk_type == "table")
            n_footnotes = sum(1 for c in chunks if c.chunk_type == "footnote")
            print(
                f"      {len(chunks)} chunks loaded from cache "
                f"({n_captions} captions, {n_tables} table, {n_footnotes} footnote)."
            )
            return chunks
        else:
            print(
                f"[1/5] Cache version mismatch "
                f"({cached_version!r} in cache vs {CACHE_VERSION!r} required). "
                "Re-running Docling — this may take a few minutes."
            )

    # Fresh parse
    chunks = parse_pdf(pdf_path)

    # Write cache (include version so future runs can detect staleness)
    cache_data = {
        "version": CACHE_VERSION,
        "pdf": pdf_path.name,
        "n_chunks": len(chunks),
        "chunks": _chunks_to_dicts(chunks),
    }
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(cache_data, f, ensure_ascii=False, indent=1)
    print(f"      Parse cached to: {cache_path.name}")
    return chunks


def _fallback_parse(pdf_path: Path) -> list[Chunk]:
    """
    Basic paragraph-level text extraction using pypdf as a fallback.
    No section metadata, no element classification.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError(
            "Neither docling nor pypdf is installed. "
            "Install at least one: pip install docling"
        )

    reader = PdfReader(str(pdf_path))
    chunks: list[Chunk] = []
    idx = 0
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        for para in text.split("\n\n"):
            para = para.strip()
            if len(para) > 40:  # skip very short fragments
                chunks.append(Chunk(
                    text=para,
                    chunk_type="text",
                    page=page_num + 1,
                    index=idx,
                ))
                idx += 1
    print(f"      {len(chunks)} chunks extracted (fallback mode).")
    return chunks


def _infer_chunk_type(text: str) -> str:
    """
    Heuristically classify a chunk as equation, table, caption, or text.
    Used to annotate retrieval context for the LLM.
    """
    eq_markers = ["=", "∑", "Σ", "β", "γ", "Γ", "α", "λ", "argmin", "argmax"]
    table_markers = ["|", "\t", "  |  "]
    caption_markers = ["Table ", "Figure ", "Appendix ", "Panel "]

    if any(m in text for m in caption_markers[:3]) and len(text) < 200:
        return "caption"
    if sum(text.count(m) for m in table_markers) >= 3:
        return "table"
    if sum(text.count(m) for m in eq_markers) >= 2:
        return "equation"
    return "text"


def _collapse(group: list[Chunk]) -> Chunk:
    """Merge a group of same-section chunks into a single context block."""
    if len(group) == 1:
        return group[0]
    return Chunk(
        index=group[0].index,
        section=group[0].section,
        text="\n\n".join(c.text for c in group),
        page=group[0].page,
        chunk_type=group[0].chunk_type,
        doc_item_type=group[0].doc_item_type,
        rrf_score=max(c.rrf_score for c in group),  # best constituent score
    )


def merge_adjacent_same_section(chunks: list[Chunk]) -> list[Chunk]:
    """
    Post-retrieval merge: consecutive retrieved chunks sharing the same section
    label are joined into one context block.

    Lightweight approximation of the Auto-Merge algorithm described in
    Lu et al. (HiChunk, 2025) [arXiv:2509.11552]. When RRF returns several
    fragments from the same appendix table (e.g. a large characteristic definition table),
    consolidating them into one block gives the LLM contiguous context rather
    than isolated snippets.
    """
    if len(chunks) <= 1:
        return chunks
    ordered = sorted(chunks, key=lambda c: c.index)
    merged, group = [], [ordered[0]]
    for chunk in ordered[1:]:
        if chunk.section == group[-1].section:
            group.append(chunk)
        else:
            merged.append(_collapse(group))
            group = [chunk]
    merged.append(_collapse(group))
    return merged
