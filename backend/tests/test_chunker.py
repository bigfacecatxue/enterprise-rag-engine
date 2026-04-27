import uuid

from rag_engine.ingestion.chunker import (
    _merge_cross_page_tables,
    _segment_blocks,
    _split_table,
    create_chunks,
)


# --- Existing tests (unchanged behavior) ---


def test_create_chunks_empty_input():
    """Empty text list should return no chunks."""
    chunks = create_chunks([], document_id="doc1", source_file="test.pdf")
    assert chunks == []


def test_create_chunks_produces_only_children():
    """Pseudo-parent strategy emits only child chunks."""
    texts = ["Hello world. " * 50]
    chunks = create_chunks(
        texts,
        document_id="doc1",
        source_file="test.pdf",
        company_name="TestCorp",
        parent_chunk_size=2048,
        child_chunk_size=512,
        child_chunk_overlap=50,
    )
    assert len(chunks) > 0
    assert all(c.metadata.chunk_type == "child" for c in chunks)


def test_create_chunks_sequence_index_is_dense_and_ordered():
    """sequence_index should be 0..N-1 across all children of a document."""
    texts = ["Content. " * 100]
    chunks = create_chunks(
        texts,
        document_id="doc1",
        source_file="test.pdf",
        child_chunk_size=256,
    )
    indices = [c.metadata.sequence_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_create_chunks_metadata_preserved():
    """Chunk metadata should match input parameters."""
    texts = ["Some content for testing."]
    chunks = create_chunks(
        texts,
        document_id="doc123",
        source_file="report.pdf",
        company_name="ACME",
    )
    for chunk in chunks:
        assert chunk.metadata.document_id == "doc123"
        assert chunk.metadata.source_file == "report.pdf"
        assert chunk.metadata.company_name == "ACME"


def test_create_chunks_no_parent_id_with_pseudo_parents():
    """Pseudo-parent children carry parent_id=None — neighbours are
    looked up at retrieval time via sequence_index."""
    texts = ["Content. " * 100]
    chunks = create_chunks(
        texts,
        document_id="doc1",
        source_file="test.pdf",
        child_chunk_size=512,
    )
    assert chunks
    assert all(c.metadata.parent_id is None for c in chunks)


def test_create_chunks_ids_are_valid_uuids():
    """All chunk IDs should be valid UUIDs."""
    texts = ["Test content for chunking."]
    chunks = create_chunks(texts, document_id="mydoc", source_file="test.pdf")
    for chunk in chunks:
        uuid.UUID(chunk.id)  # raises if not a valid UUID


# --- Table-aware tests ---


def test_segment_blocks_detects_tables():
    """Should split text into text and table blocks."""
    text = "Some prose.\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\nMore prose."
    blocks = _segment_blocks(text)

    types = [t for _, t in blocks]
    assert "table" in types
    assert "text" in types


def test_segment_blocks_pure_text():
    """Text without tables should be a single text block."""
    text = "Just some text.\n\nMore text here."
    blocks = _segment_blocks(text)
    assert all(t == "text" for _, t in blocks)


def test_split_table_small_table_intact():
    """A small table should not be split."""
    table = "| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    result = _split_table(table, max_size=1000)
    assert len(result) == 1
    assert result[0] == table


def test_split_table_preserves_header():
    """Each split piece should start with the header row."""
    rows = ["| A | B |", "|---|---|"]
    for i in range(20):
        rows.append(f"| {i} | val{i} |")
    table = "\n".join(rows)

    result = _split_table(table, max_size=100)
    assert len(result) > 1
    for piece in result:
        assert piece.startswith("| A | B |")
        assert "|---|---|" in piece


def test_split_table_no_mid_row_split():
    """Table splits should happen at row boundaries only."""
    rows = ["| Col1 | Col2 |", "|---|---|"]
    for i in range(10):
        rows.append(f"| value_{i}_aaaa | value_{i}_bbbb |")
    table = "\n".join(rows)

    result = _split_table(table, max_size=150)
    for piece in result:
        lines = piece.strip().split("\n")
        for line in lines:
            stripped = line.strip()
            if stripped:
                assert stripped.startswith("|") and stripped.endswith("|")


def test_merge_cross_page_tables():
    """Tables spanning page boundaries should be merged."""
    page1 = "Some text.\n\n| A | B |\n|---|---|\n| 1 | 2 |"
    page2 = "| 3 | 4 |\n| 5 | 6 |\n\nMore text."
    result = _merge_cross_page_tables([page1, page2])

    # The table rows should be contiguous (no double newline between them)
    assert "| 2 |\n| 3 |" in result


def test_merge_no_cross_page_table():
    """Pages without spanning tables should join with double newline."""
    page1 = "Some text on page 1."
    page2 = "Some text on page 2."
    result = _merge_cross_page_tables([page1, page2])
    assert "\n\n" in result


def test_table_chunk_has_table_content_type():
    """Chunks containing only table content should have content_type='table'."""
    texts = ["| Revenue | 100 |\n|---|---|\n| Cost | 50 |"]
    chunks = create_chunks(
        texts,
        document_id="doc1",
        source_file="test.pdf",
        parent_chunk_size=2048,
        child_chunk_size=2048,
    )
    children = [c for c in chunks if c.metadata.chunk_type == "child"]
    assert any(c.metadata.content_type == "table" for c in children)


def test_table_and_text_children_have_distinct_content_types():
    """With pseudo-parents there's no parent-level content_type, but
    each child still carries its own ('text' or 'table')."""
    texts = [
        "Some introductory text about revenue.\n\n"
        "| Revenue | 2022 | 2021 |\n|---|---|---|\n| Total | 100 | 90 |\n\n"
        "More analysis text follows the table."
    ]
    chunks = create_chunks(
        texts,
        document_id="doc1",
        source_file="test.pdf",
        child_chunk_size=2000,
    )
    types = {c.metadata.content_type for c in chunks}
    assert "text" in types
    assert "table" in types


def test_text_only_content_type():
    """Chunks without tables should have content_type='text'."""
    texts = ["Just regular text content without any tables."]
    chunks = create_chunks(texts, document_id="doc1", source_file="test.pdf")
    for chunk in chunks:
        assert chunk.metadata.content_type == "text"


def test_table_block_includes_heading_context():
    """Table blocks should include preceding heading for embedding context."""
    text = "## Consolidated Statement of Cash Flows\n\n| Item | Amount |\n|---|---|\n| Capex | 1234 |"
    blocks = _segment_blocks(text)
    table_blocks = [(c, t) for c, t in blocks if t == "table"]
    assert len(table_blocks) >= 1
    assert "Cash Flow" in table_blocks[0][0]
    assert "| Capex | 1234 |" in table_blocks[0][0]


def test_table_block_with_multiline_context():
    """Table should get last few lines of preceding text as context."""
    text = (
        "This is the first paragraph.\n\n"
        "Revenue by Segment\n"
        "(in millions)\n\n"
        "| Segment | 2022 | 2021 |\n|---|---|---|\n| North America | 500 | 450 |"
    )
    blocks = _segment_blocks(text)
    table_blocks = [(c, t) for c, t in blocks if t == "table"]
    assert "Revenue by Segment" in table_blocks[0][0]
    assert "(in millions)" in table_blocks[0][0]


def test_table_block_without_preceding_text():
    """Table at start of text should work without context."""
    text = "| A | B |\n|---|---|\n| 1 | 2 |"
    blocks = _segment_blocks(text)
    assert len(blocks) == 1
    assert blocks[0][1] == "table"
