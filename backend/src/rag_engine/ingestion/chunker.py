"""Table-aware parent-child chunking for RAG.

Detects markdown tables in parsed output and keeps them intact (or splits
at row boundaries for large tables). Regular text uses RecursiveCharacterTextSplitter.
"""

from __future__ import annotations

import hashlib
import re
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_engine.models.schemas import Chunk, ChunkMetadata


def _deterministic_uuid(seed: str) -> str:
    """Generate a deterministic UUID from a seed string."""
    return str(uuid.UUID(hashlib.md5(seed.encode()).hexdigest()))


# ---------------------------------------------------------------------------
# Pre-processing: merge cross-page tables
# ---------------------------------------------------------------------------


def _merge_cross_page_tables(pages: list[str]) -> str:
    """Join pages, merging tables that span page boundaries."""
    if not pages:
        return ""
    merged_parts: list[str] = []
    for page in pages:
        if not merged_parts:
            merged_parts.append(page)
            continue
        prev = merged_parts[-1]
        prev_lines = prev.rstrip().split("\n")
        curr_lines = page.lstrip().split("\n")
        prev_ends_table = bool(prev_lines and prev_lines[-1].strip().startswith("|"))
        curr_starts_table = bool(curr_lines and curr_lines[0].strip().startswith("|"))
        if prev_ends_table and curr_starts_table:
            merged_parts[-1] = prev.rstrip() + "\n" + page.lstrip()
        else:
            merged_parts.append(page)
    return "\n\n".join(merged_parts)


# ---------------------------------------------------------------------------
# Segment text into typed blocks
# ---------------------------------------------------------------------------


def _is_table_line(line: str) -> bool:
    """Check if a line is part of a markdown table."""
    stripped = line.strip()
    return bool(stripped) and stripped.startswith("|") and stripped.endswith("|")


def _segment_blocks(text: str) -> list[tuple[str, str]]:
    """Split text into (content, type) blocks where type is 'text' or 'table'.

    Table blocks are enriched with preceding heading/text context so that
    table chunks carry enough semantic information for embedding.
    """
    lines = text.split("\n")
    raw_blocks: list[tuple[str, str]] = []
    current_lines: list[str] = []
    current_type: str | None = None

    for line in lines:
        line_type = "table" if _is_table_line(line) else "text"

        if current_type is None:
            current_type = line_type

        if line_type != current_type and current_lines:
            block_text = "\n".join(current_lines).strip()
            if block_text:
                raw_blocks.append((block_text, current_type))
            current_lines = []
            current_type = line_type

        current_lines.append(line)

    if current_lines and current_type is not None:
        block_text = "\n".join(current_lines).strip()
        if block_text:
            raw_blocks.append((block_text, current_type))

    # Enrich table blocks with preceding text context (headings, labels)
    blocks: list[tuple[str, str]] = []
    last_text_context = ""
    for content, block_type in raw_blocks:
        if block_type == "text":
            # Keep trailing lines as context for the next table block
            context_lines = content.strip().split("\n")
            last_text_context = "\n".join(context_lines[-3:])
            blocks.append((content, "text"))
        else:
            if last_text_context:
                blocks.append((last_text_context + "\n\n" + content, "table"))
            else:
                blocks.append((content, "table"))
    return blocks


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
    parent_chunk_size: int = 2048,
    child_chunk_size: int = 512,
    child_chunk_overlap: int = 50,
) -> list[Chunk]:
    """Create table-aware parent-child chunks from parsed markdown pages.

    Tables are kept intact or split at row boundaries.
    Regular text uses RecursiveCharacterTextSplitter.
    """
    if not texts:
        return []

    # Build page offset mapping for page number estimation
    element_offsets: list[tuple[int, int]] = []
    offset = 0
    for i, t in enumerate(texts):
        element_offsets.append((offset, i))
        offset += len(t) + 2

    def _page_for_offset(char_offset: int) -> int:
        """Estimate page number from character offset (1-indexed)."""
        page_idx = 0
        for start, idx in element_offsets:
            if start <= char_offset:
                page_idx = idx
            else:
                break
        return page_idx + 1

    # Merge cross-page tables and segment into typed blocks
    full_text = _merge_cross_page_tables(texts)
    blocks = _segment_blocks(full_text)

    # Split each block into child-sized pieces
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=child_chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    child_pieces: list[tuple[str, str]] = []  # (text, content_type)
    for block_text, block_type in blocks:
        if block_type == "table":
            for piece in _split_table(block_text, child_chunk_size):
                child_pieces.append((piece, "table"))
        else:
            for piece in child_splitter.split_text(block_text):
                child_pieces.append((piece, "text"))

    # Group child pieces into parents
    parent_groups: list[list[tuple[str, str]]] = []
    current_group: list[tuple[str, str]] = []
    current_size = 0

    for piece_text, piece_type in child_pieces:
        piece_len = len(piece_text)
        if current_size + piece_len > parent_chunk_size and current_group:
            parent_groups.append(current_group)
            current_group = []
            current_size = 0
        current_group.append((piece_text, piece_type))
        current_size += piece_len + 2  # +2 for join separator
    if current_group:
        parent_groups.append(current_group)

    # Build Chunk objects with parent-child relationships
    chunks: list[Chunk] = []
    text_offset = 0

    for i, group in enumerate(parent_groups):
        parent_text = "\n\n".join(t for t, _ in group)
        parent_types = {ct for _, ct in group}
        parent_content_type = (
            "table" if parent_types == {"table"}
            else "mixed" if "table" in parent_types
            else "text"
        )
        parent_uuid = _deterministic_uuid(f"{document_id}_p_{i}_{parent_text[:64]}")
        page_num = _page_for_offset(text_offset)

        chunks.append(Chunk(
            id=parent_uuid,
            text=parent_text,
            metadata=ChunkMetadata(
                document_id=document_id,
                source_file=source_file,
                company_name=company_name,
                page_number=page_num,
                chunk_type="parent",
                parent_id=None,
                content_type=parent_content_type,
            ),
        ))

        for j, (child_text, child_type) in enumerate(group):
            child_uuid = _deterministic_uuid(
                f"{document_id}_c_{i}_{j}_{child_text[:64]}"
            )
            chunks.append(Chunk(
                id=child_uuid,
                text=child_text,
                metadata=ChunkMetadata(
                    document_id=document_id,
                    source_file=source_file,
                    company_name=company_name,
                    page_number=page_num,
                    chunk_type="child",
                    parent_id=parent_uuid,
                    content_type=child_type,
                ),
            ))

        text_offset += len(parent_text) + 2

    return chunks
