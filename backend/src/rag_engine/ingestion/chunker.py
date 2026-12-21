"""Table-aware parent-child chunking for RAG.

Detects markdown tables in parsed output and keeps them intact (or splits
at row boundaries for large tables). Regular text uses RecursiveCharacterTextSplitter.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from bisect import bisect_right

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_engine.ingestion.filing import detect_filing
from rag_engine.models.schemas import Chunk, ChunkMetadata


def _deterministic_uuid(seed: str) -> str:
    """Generate a deterministic UUID from a seed string."""
    return str(uuid.UUID(hashlib.md5(seed.encode()).hexdigest()))


# ---------------------------------------------------------------------------
# Pre-processing: merge cross-page tables
# ---------------------------------------------------------------------------


def _merge_pages(pages: list[str]) -> tuple[str, list[int]]:
    """Join pages, merging tables that span page boundaries.

    Returns ``(full_text, page_starts)`` where ``page_starts[i]`` is the
    character offset in ``full_text`` at which page ``i`` begins. Page
    boundaries survive table merging, so a chunk can be mapped back to its
    true page with :func:`_page_for_offset`.
    """
    if not pages:
        return "", []
    parts: list[str] = []
    # Per merged part: (offset within the part, page index) for each page
    # whose text starts inside it.
    part_pages: list[list[tuple[int, int]]] = []
    for i, page in enumerate(pages):
        if parts and not page.strip():
            # A blank page holds no text, but must still count as a page. It
            # starts where the previous text ends, so nothing maps to it.
            part_pages[-1].append((len(parts[-1].rstrip()), i))
            continue
        if parts:
            prev = parts[-1]
            prev_lines = prev.rstrip().split("\n")
            curr_lines = page.lstrip().split("\n")
            prev_ends_table = bool(prev_lines and prev_lines[-1].strip().startswith("|"))
            curr_starts_table = bool(curr_lines and curr_lines[0].strip().startswith("|"))
            if prev_ends_table and curr_starts_table:
                head = prev.rstrip() + "\n"
                part_pages[-1].append((len(head), i))
                parts[-1] = head + page.lstrip()
                continue
        parts.append(page)
        part_pages.append([(0, i)])

    page_starts = [0] * len(pages)
    offset = 0
    for part, rel_pages in zip(parts, part_pages, strict=True):
        for rel, idx in rel_pages:
            page_starts[idx] = offset + rel
        offset += len(part) + 2  # "\n\n" join separator
    return "\n\n".join(parts), page_starts


def _merge_cross_page_tables(pages: list[str]) -> str:
    """Join pages, merging tables that span page boundaries (text only)."""
    return _merge_pages(pages)[0]


def _page_for_offset(page_starts: list[int], offset: int) -> int:
    """Map a character offset in the merged text to a 1-indexed page number."""
    if not page_starts:
        return 1
    return max(0, bisect_right(page_starts, offset) - 1) + 1


def _locate(full_text: str, needle: str, cursor: int) -> int:
    """Return the offset of `needle` in `full_text` at or after `cursor`.

    Called once per child chunk, in document order, with `cursor` set to the
    previous chunk's offset. Must never return a negative value: when the
    exact needle is not found (the splitter may have normalised whitespace
    at the edges), fall back gracefully rather than failing ingestion.
    """
    pos = full_text.find(needle, cursor)
    if pos >= 0:
        return pos
    # The splitter strips whitespace at piece edges, so the interior of the
    # piece is usually still verbatim: retry with a shorter prefix. Guard the
    # prefix length so a tiny needle (e.g. a one-cell table row) cannot match
    # some unrelated earlier occurrence and drag the page backwards.
    prefix = needle.strip()[:100]
    if len(prefix) >= 20:
        pos = full_text.find(prefix, cursor)
        if pos >= 0:
            return pos
    # Give up: stay on the previous chunk's page and keep moving forward.
    return cursor


# ---------------------------------------------------------------------------
# Segment text into typed blocks
# ---------------------------------------------------------------------------


def _is_table_line(line: str) -> bool:
    """Check if a line is part of a markdown table."""
    stripped = line.strip()
    return bool(stripped) and stripped.startswith("|") and stripped.endswith("|")


def _flush_block(
    lines: list[str], block_type: str, start: int, out: list[tuple[str, str, int]]
) -> None:
    """Append (stripped_text, type, absolute_start_offset) if non-empty."""
    joined = "\n".join(lines)
    block_text = joined.strip()
    if block_text:
        lead = len(joined) - len(joined.lstrip())
        out.append((block_text, block_type, start + lead))


def _segment_blocks_with_offsets(text: str) -> list[tuple[str, str, int]]:
    """Split text into (content, type, start_offset) blocks.

    ``type`` is 'text' or 'table'. ``start_offset`` is the absolute offset in
    ``text`` of the block's own content; for table blocks it points at the
    table itself, not at the heading context that gets prepended below.
    """
    raw_blocks: list[tuple[str, str, int]] = []
    current_lines: list[str] = []
    current_type: str | None = None
    current_start = 0
    line_offset = 0

    for line in text.split("\n"):
        line_type = "table" if _is_table_line(line) else "text"

        if current_type is None:
            current_type = line_type
            current_start = line_offset

        if line_type != current_type and current_lines:
            _flush_block(current_lines, current_type, current_start, raw_blocks)
            current_lines = []
            current_type = line_type
            current_start = line_offset

        current_lines.append(line)
        line_offset += len(line) + 1  # +1 for the "\n" split on

    if current_lines and current_type is not None:
        _flush_block(current_lines, current_type, current_start, raw_blocks)

    # Enrich table blocks with preceding text context (headings, labels)
    blocks: list[tuple[str, str, int]] = []
    last_text_context = ""
    for content, block_type, start in raw_blocks:
        if block_type == "text":
            # Keep trailing lines as context for the next table block
            context_lines = content.strip().split("\n")
            last_text_context = "\n".join(context_lines[-3:])
            blocks.append((content, "text", start))
        elif last_text_context:
            blocks.append((last_text_context + "\n\n" + content, "table", start))
        else:
            blocks.append((content, "table", start))
    return blocks


def _segment_blocks(text: str) -> list[tuple[str, str]]:
    """Split text into (content, type) blocks where type is 'text' or 'table'."""
    return [(content, block_type) for content, block_type, _ in _segment_blocks_with_offsets(text)]


# ---------------------------------------------------------------------------
# Split large tables at row boundaries
# ---------------------------------------------------------------------------


def _split_table(table_text: str, max_size: int) -> list[str]:
    """Split a markdown table into chunks that fit within max_size.

    Each chunk gets the header row(s) prepended. Splits at row boundaries only.
    """
    lines = table_text.strip().split("\n")
    if not lines:
        return [table_text]

    # Identify header: first row + optional separator (|---|---|)
    header_lines: list[str] = [lines[0]]
    data_start = 1
    if len(lines) > 1 and re.match(r"^\|[\s\-:|]+\|$", lines[1].strip()):
        header_lines.append(lines[1])
        data_start = 2

    header = "\n".join(header_lines)
    header_size = len(header) + 1  # +1 for newline

    # If entire table fits, return as-is
    if len(table_text) <= max_size:
        return [table_text]

    data_rows = lines[data_start:]
    if not data_rows:
        return [table_text]

    chunks: list[str] = []
    current_rows: list[str] = []
    current_size = header_size

    for row in data_rows:
        row_size = len(row) + 1
        if current_size + row_size > max_size and current_rows:
            chunks.append(header + "\n" + "\n".join(current_rows))
            current_rows = []
            current_size = header_size
        current_rows.append(row)
        current_size += row_size

    if current_rows:
        chunks.append(header + "\n" + "\n".join(current_rows))

    return chunks if chunks else [table_text]


# ---------------------------------------------------------------------------
# Main chunking
# ---------------------------------------------------------------------------


def create_chunks(
    texts: list[str],
    document_id: str,
    source_file: str,
    company_name: str = "",
    parent_chunk_size: int = 2048,  # accepted for compat; pseudo-parents ignore
    child_chunk_size: int = 512,
    child_chunk_overlap: int = 50,
) -> list[Chunk]:
    """Create table-aware child chunks with global sequence indices.

    No parent objects are emitted: with the pseudo-parents strategy, parent
    context is recovered at retrieval time by querying Qdrant for neighbours
    of each reranked child within the same document (using `sequence_index`).
    """
    del parent_chunk_size  # pseudo-parents don't need a parent size

    if not texts:
        return []

    filing = detect_filing(texts)

    # Merge cross-page tables (keeping page start offsets) and segment into
    # typed blocks that remember where they sit in the merged text.
    full_text, page_starts = _merge_pages(texts)
    blocks = _segment_blocks_with_offsets(full_text)

    # Split each block into child-sized pieces
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=child_chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    # (text, content_type, page_number). Each piece is located in full_text
    # by searching forward from the previous piece, so overlap, prepended
    # table headers and heading context never skew the page mapping.
    child_pieces: list[tuple[str, str, int]] = []
    for block_text, block_type, block_start in blocks:
        cursor = block_start
        if block_type == "table":
            for piece in _split_table(block_text, child_chunk_size):
                # Header rows and heading context are repeated in every
                # piece; the last line is always a data row unique to it.
                needle = piece.rstrip().rsplit("\n", 1)[-1]
                cursor = _locate(full_text, needle, cursor)
                child_pieces.append((piece, "table", _page_for_offset(page_starts, cursor)))
        else:
            for piece in child_splitter.split_text(block_text):
                cursor = _locate(full_text, piece, cursor)
                child_pieces.append((piece, "text", _page_for_offset(page_starts, cursor)))

    if not child_pieces:
        return []

    chunks: list[Chunk] = []
    for n, (child_text, child_type, page_num) in enumerate(child_pieces):
        child_uuid = _deterministic_uuid(
            f"{document_id}_c_{n}_{child_text[:64]}"
        )
        chunks.append(Chunk(
            id=child_uuid,
            text=child_text,
            metadata=ChunkMetadata(
                document_id=document_id,
                source_file=source_file,
                company_name=company_name,
                filing_type=filing.filing_type,
                fiscal_year=filing.fiscal_year,
                period_end=filing.period_end,
                page_number=page_num,
                chunk_type="child",
                parent_id=None,
                content_type=child_type,
                sequence_index=n,
            ),
        ))

    return chunks
