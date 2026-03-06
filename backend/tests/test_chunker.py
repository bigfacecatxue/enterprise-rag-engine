from rag_engine.ingestion.chunker import create_chunks


def test_create_chunks_empty_input():
    """Empty text list should return no chunks."""
    chunks = create_chunks([], document_id="doc1", source_file="test.pdf")
    assert chunks == []


def test_create_chunks_produces_parents_and_children():
    """Should create both parent and child chunks."""
    texts = ["Hello world. " * 50]  # ~650 chars → 1 parent, potentially multiple children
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

    parents = [c for c in chunks if c.metadata.chunk_type == "parent"]
    children = [c for c in chunks if c.metadata.chunk_type == "child"]
    assert len(parents) >= 1
    assert len(children) >= 1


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


def test_create_chunks_child_references_parent():
    """Child chunks should reference their parent's ID."""
    texts = ["Content. " * 100]  # Enough text for parent + children
    chunks = create_chunks(
        texts,
        document_id="doc1",
        source_file="test.pdf",
        parent_chunk_size=2048,
        child_chunk_size=512,
    )
    parents = {c.id for c in chunks if c.metadata.chunk_type == "parent"}
    children = [c for c in chunks if c.metadata.chunk_type == "child"]
    for child in children:
        assert child.metadata.parent_id in parents


def test_create_chunks_ids_are_valid_uuids():
    """All chunk IDs should be valid UUIDs."""
    import uuid

    texts = ["Test content for chunking."]
    chunks = create_chunks(texts, document_id="mydoc", source_file="test.pdf")
    for chunk in chunks:
        uuid.UUID(chunk.id)  # raises if not a valid UUID
