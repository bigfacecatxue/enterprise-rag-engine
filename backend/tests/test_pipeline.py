from unittest.mock import patch

import pytest

from rag_engine.ingestion.pipeline import ingest_pdf


@pytest.mark.asyncio
async def test_ingest_into_collection_of_another_model_deletes_nothing(mock_store, mock_embedder):
    """The old chunks must survive if the new vectors can't be stored."""
    mock_store.ensure_collection.side_effect = ValueError("384-dimension vectors")

    with pytest.raises(ValueError, match="384-dimension"):
        await ingest_pdf(mock_store, "a.pdf", embedder=mock_embedder)

    mock_store.delete_document.assert_not_called()


@pytest.mark.asyncio
@patch("rag_engine.ingestion.pipeline.settings")
@patch("rag_engine.ingestion.pipeline.parse_pdf")
@patch("rag_engine.ingestion.pipeline.create_chunks")
@patch("rag_engine.ingestion.pipeline.generate_document_id")
async def test_ingest_pdf_full_pipeline(
    mock_gen_id, mock_chunk, mock_parse, mock_settings, mock_store, mock_embedder
):
    """Full pipeline should parse, chunk, embed, and upsert."""
    mock_settings.parse_cache_enabled = False
    mock_settings.collection_name = "documents"
    mock_settings.parent_chunk_size = 8000
    mock_settings.chunk_size = 2000
    mock_settings.chunk_overlap = 200
    mock_settings.contextual_embedding_enabled = False
    mock_gen_id.return_value = "doc123"
    mock_parse.return_value = ["Some text content."]

    from rag_engine.models.schemas import Chunk, ChunkMetadata

    mock_chunk.return_value = [
        Chunk(
            id="doc123_c_001",
            text="Some text content.",
            metadata=ChunkMetadata(
                document_id="doc123",
                source_file="test.pdf",
                company_name="TestCorp",
                page_number=1,
                chunk_type="child",
                parent_id="doc123_p_001",
            ),
        )
    ]

    doc_id, count = await ingest_pdf(
        store=mock_store,
        file_path="/fake/test.pdf",
        company_name="TestCorp",
        embedder=mock_embedder,
    )

    assert doc_id == "doc123"
    assert count == 1
    mock_store.upsert.assert_awaited_once()


@pytest.mark.asyncio
@patch("rag_engine.ingestion.pipeline.settings")
@patch("rag_engine.ingestion.pipeline.parse_pdf")
@patch("rag_engine.ingestion.pipeline.create_chunks")
@patch("rag_engine.ingestion.pipeline.generate_document_id")
async def test_ingest_pdf_empty_chunks(
    mock_gen_id, mock_chunk, mock_parse, mock_settings, mock_store, mock_embedder
):
    """Pipeline should handle empty chunk result gracefully."""
    mock_settings.parse_cache_enabled = False
    mock_settings.collection_name = "documents"
    mock_settings.contextual_embedding_enabled = False
    mock_gen_id.return_value = "doc123"
    mock_parse.return_value = []
    mock_chunk.return_value = []

    doc_id, count = await ingest_pdf(
        store=mock_store,
        file_path="/fake/empty.pdf",
        embedder=mock_embedder,
    )

    assert doc_id == "doc123"
    assert count == 0
    mock_store.upsert.assert_not_called()


@pytest.mark.asyncio
@patch("rag_engine.ingestion.pipeline.settings")
@patch("rag_engine.ingestion.pipeline.parse_pdf")
@patch("rag_engine.ingestion.pipeline.create_chunks")
@patch("rag_engine.ingestion.pipeline.generate_document_id")
async def test_ingest_pdf_deletes_stale_points_before_upsert(
    mock_gen_id, mock_chunk, mock_parse, mock_settings, mock_store, mock_embedder
):
    """Re-ingesting a document must remove its previous points first, and only
    after parsing succeeded (never wipe data on a failed parse)."""
    from rag_engine.models.schemas import Chunk, ChunkMetadata

    mock_settings.parse_cache_enabled = False
    mock_settings.collection_name = "documents"
    mock_settings.parent_chunk_size = 8000
    mock_settings.chunk_size = 2000
    mock_settings.chunk_overlap = 200
    mock_settings.contextual_embedding_enabled = False
    mock_settings.ingestion_batch_size = 32
    mock_gen_id.return_value = "doc123"
    mock_parse.return_value = ["Some text content."]
    mock_chunk.return_value = [
        Chunk(
            id="doc123_c_001",
            text="Some text content.",
            metadata=ChunkMetadata(document_id="doc123", source_file="test.pdf"),
        )
    ]

    await ingest_pdf(store=mock_store, file_path="/fake/test.pdf", embedder=mock_embedder)

    mock_store.delete_document.assert_awaited_once_with("documents", "doc123")

    # Ordering: delete happens before the first upsert.
    names = [c[0] for c in mock_store.mock_calls]
    assert names.index("delete_document") < names.index("upsert")


@pytest.mark.asyncio
@patch("rag_engine.ingestion.pipeline.settings")
@patch("rag_engine.ingestion.pipeline.parse_pdf")
@patch("rag_engine.ingestion.pipeline.generate_document_id")
async def test_ingest_pdf_parse_failure_does_not_delete(
    mock_gen_id, mock_parse, mock_settings, mock_store, mock_embedder
):
    """A parse error must propagate without touching existing points."""
    mock_settings.parse_cache_enabled = False
    mock_settings.collection_name = "documents"
    mock_gen_id.return_value = "doc123"
    mock_parse.side_effect = RuntimeError("corrupt pdf")

    with pytest.raises(RuntimeError):
        await ingest_pdf(store=mock_store, file_path="/fake/test.pdf", embedder=mock_embedder)

    mock_store.delete_document.assert_not_called()
