from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_engine.ingestion.pipeline import ensure_collection, ingest_pdf


@pytest.mark.asyncio
async def test_ensure_collection_creates_when_missing():
    """Should create collection if it doesn't exist."""
    client = AsyncMock()
    client.get_collections.return_value = MagicMock(collections=[])

    await ensure_collection(client, "test_collection", 1024)

    client.create_collection.assert_called_once()
    vectors = client.create_collection.call_args.kwargs["vectors_config"]
    assert vectors["dense"].size == 1024
    call_kwargs = client.create_collection.call_args
    assert call_kwargs.kwargs["collection_name"] == "test_collection"


def _client_with_collection(dense_dim: int) -> AsyncMock:
    existing = MagicMock()
    existing.name = "test_collection"
    client = AsyncMock()
    client.get_collections.return_value = MagicMock(collections=[existing])
    info = MagicMock()
    info.config.params.vectors = {"dense": MagicMock(size=dense_dim)}
    client.get_collection.return_value = info
    return client


@pytest.mark.asyncio
async def test_ensure_collection_skips_when_exists():
    """Should not create collection if it already exists."""
    client = _client_with_collection(1024)

    await ensure_collection(client, "test_collection", 1024)

    client.create_collection.assert_not_called()


@pytest.mark.asyncio
async def test_ingest_into_collection_of_another_model_deletes_nothing(mock_embedder):
    """The old chunks must survive if the new vectors can't be stored."""
    mock_embedder.dense_dim = 1024
    client = _client_with_collection(384)

    with pytest.raises(ValueError, match="384-dimension"):
        await ingest_pdf(client, "a.pdf", collection_name="test_collection", embedder=mock_embedder)

    client.delete.assert_not_called()


@pytest.mark.asyncio
@patch("rag_engine.ingestion.pipeline.settings")
@patch("rag_engine.ingestion.pipeline.parse_pdf")
@patch("rag_engine.ingestion.pipeline.create_chunks")
@patch("rag_engine.ingestion.pipeline.generate_document_id")
async def test_ingest_pdf_full_pipeline(mock_gen_id, mock_chunk, mock_parse, mock_settings, mock_embedder):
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

    client = AsyncMock()
    client.get_collections.return_value = MagicMock(collections=[])

    doc_id, count = await ingest_pdf(
        client=client,
        file_path="/fake/test.pdf",
        company_name="TestCorp",
        embedder=mock_embedder,
    )

    assert doc_id == "doc123"
    assert count == 1
    client.upsert.assert_called_once()


@pytest.mark.asyncio
@patch("rag_engine.ingestion.pipeline.settings")
@patch("rag_engine.ingestion.pipeline.parse_pdf")
@patch("rag_engine.ingestion.pipeline.create_chunks")
@patch("rag_engine.ingestion.pipeline.generate_document_id")
async def test_ingest_pdf_empty_chunks(mock_gen_id, mock_chunk, mock_parse, mock_settings, mock_embedder):
    """Pipeline should handle empty chunk result gracefully."""
    mock_settings.parse_cache_enabled = False
    mock_settings.collection_name = "documents"
    mock_settings.contextual_embedding_enabled = False
    mock_gen_id.return_value = "doc123"
    mock_parse.return_value = []
    mock_chunk.return_value = []

    client = AsyncMock()
    client.get_collections.return_value = MagicMock(collections=[])

    doc_id, count = await ingest_pdf(
        client=client,
        file_path="/fake/empty.pdf",
        embedder=mock_embedder,
    )

    assert doc_id == "doc123"
    assert count == 0
    client.upsert.assert_not_called()


@pytest.mark.asyncio
@patch("rag_engine.ingestion.pipeline.settings")
@patch("rag_engine.ingestion.pipeline.parse_pdf")
@patch("rag_engine.ingestion.pipeline.create_chunks")
@patch("rag_engine.ingestion.pipeline.generate_document_id")
async def test_ingest_pdf_deletes_stale_points_before_upsert(
    mock_gen_id, mock_chunk, mock_parse, mock_settings, mock_embedder
):
    """Re-ingesting a document must remove its previous points first, and only
    after parsing succeeded (never wipe data on a failed parse)."""
    from qdrant_client import models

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

    client = AsyncMock()
    client.get_collections.return_value = MagicMock(collections=[])

    await ingest_pdf(client=client, file_path="/fake/test.pdf", embedder=mock_embedder)

    client.delete.assert_awaited_once()
    kwargs = client.delete.call_args.kwargs
    assert kwargs["collection_name"] == "documents"
    selector = kwargs["points_selector"]
    assert isinstance(selector, models.FilterSelector)
    cond = selector.filter.must[0]
    assert cond.key == "document_id"
    assert cond.match.value == "doc123"

    # Ordering: delete happens before the first upsert.
    names = [c[0] for c in client.mock_calls]
    assert names.index("delete") < names.index("upsert")


@pytest.mark.asyncio
@patch("rag_engine.ingestion.pipeline.settings")
@patch("rag_engine.ingestion.pipeline.parse_pdf")
@patch("rag_engine.ingestion.pipeline.generate_document_id")
async def test_ingest_pdf_parse_failure_does_not_delete(
    mock_gen_id, mock_parse, mock_settings, mock_embedder
):
    """A parse error must propagate without touching existing points."""
    mock_settings.parse_cache_enabled = False
    mock_settings.collection_name = "documents"
    mock_gen_id.return_value = "doc123"
    mock_parse.side_effect = RuntimeError("corrupt pdf")

    client = AsyncMock()
    client.get_collections.return_value = MagicMock(collections=[])

    with pytest.raises(RuntimeError):
        await ingest_pdf(client=client, file_path="/fake/test.pdf", embedder=mock_embedder)

    client.delete.assert_not_called()
