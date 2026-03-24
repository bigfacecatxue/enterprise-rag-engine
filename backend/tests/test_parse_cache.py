"""Tests for the parsed text cache layer."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_engine.ingestion.cache import load_cached_texts, save_cached_texts


class TestCacheFunctions:
    def test_save_and_load_round_trip(self, tmp_path):
        texts = ["Page 1 content.", "Page 2 content.", "Page 3 content."]
        cache_dir = str(tmp_path)

        save_cached_texts(cache_dir, "doc123", texts, "test.pdf")
        loaded = load_cached_texts(cache_dir, "doc123")

        assert loaded == texts

    def test_load_cache_miss(self, tmp_path):
        result = load_cached_texts(str(tmp_path), "nonexistent")
        assert result is None

    def test_load_corrupt_json(self, tmp_path):
        cache_file = tmp_path / "doc123.json"
        cache_file.write_text("not valid json{{{")

        result = load_cached_texts(str(tmp_path), "doc123")
        assert result is None

    def test_save_creates_directory(self, tmp_path):
        cache_dir = str(tmp_path / "nested" / "cache")
        save_cached_texts(cache_dir, "doc123", ["text"], "test.pdf")

        loaded = load_cached_texts(cache_dir, "doc123")
        assert loaded == ["text"]

    def test_saved_json_has_metadata(self, tmp_path):
        save_cached_texts(str(tmp_path), "doc123", ["p1", "p2"], "report.pdf")

        data = json.loads((tmp_path / "doc123.json").read_text())
        assert data["document_id"] == "doc123"
        assert data["source_file"] == "report.pdf"
        assert data["page_count"] == 2
        assert data["format"] == "pymupdf4llm"
        assert data["texts"] == ["p1", "p2"]

    def test_old_format_cache_triggers_miss(self, tmp_path):
        """Cache entries without format='pymupdf4llm' should be treated as stale."""
        cache_file = tmp_path / "doc123.json"
        old_data = {
            "document_id": "doc123",
            "source_file": "test.pdf",
            "page_count": 1,
            "texts": ["old parsed text"],
        }
        cache_file.write_text(json.dumps(old_data))

        result = load_cached_texts(str(tmp_path), "doc123")
        assert result is None


class TestPipelineCacheIntegration:
    @pytest.mark.asyncio
    @patch("rag_engine.ingestion.pipeline.settings")
    @patch("rag_engine.ingestion.pipeline.create_chunks")
    @patch("rag_engine.ingestion.pipeline.generate_document_id")
    @patch("rag_engine.ingestion.pipeline.parse_pdf")
    async def test_cache_prevents_reparse(
        self, mock_parse, mock_gen_id, mock_chunk, mock_settings, tmp_path
    ):
        from rag_engine.ingestion.pipeline import ingest_pdf

        mock_settings.parse_cache_enabled = True
        mock_settings.parse_cache_dir = str(tmp_path)
        mock_settings.collection_name = "documents"
        mock_settings.parent_chunk_size = 8000
        mock_settings.chunk_size = 2000
        mock_settings.chunk_overlap = 200
        mock_gen_id.return_value = "doc123"
        mock_parse.return_value = ["Page 1 text."]
        mock_chunk.return_value = []

        client = AsyncMock()
        client.get_collections.return_value = MagicMock(collections=[])

        # First call: parses and caches
        await ingest_pdf(client=client, file_path="/fake/test.pdf", embedder=MagicMock())
        assert mock_parse.call_count == 1

        # Second call: should use cache, not parse again
        await ingest_pdf(client=client, file_path="/fake/test.pdf", embedder=MagicMock())
        assert mock_parse.call_count == 1  # still 1

    @pytest.mark.asyncio
    @patch("rag_engine.ingestion.pipeline.settings")
    @patch("rag_engine.ingestion.pipeline.create_chunks")
    @patch("rag_engine.ingestion.pipeline.generate_document_id")
    @patch("rag_engine.ingestion.pipeline.parse_pdf")
    async def test_force_reparse_bypasses_cache(
        self, mock_parse, mock_gen_id, mock_chunk, mock_settings, tmp_path
    ):
        from rag_engine.ingestion.pipeline import ingest_pdf

        mock_settings.parse_cache_enabled = True
        mock_settings.parse_cache_dir = str(tmp_path)
        mock_settings.collection_name = "documents"
        mock_settings.parent_chunk_size = 8000
        mock_settings.chunk_size = 2000
        mock_settings.chunk_overlap = 200
        mock_gen_id.return_value = "doc123"
        mock_parse.return_value = ["Page 1 text."]
        mock_chunk.return_value = []

        client = AsyncMock()
        client.get_collections.return_value = MagicMock(collections=[])

        # First call: parses and caches
        await ingest_pdf(client=client, file_path="/fake/test.pdf", embedder=MagicMock())

        # Second call with force_reparse: should parse again
        await ingest_pdf(
            client=client, file_path="/fake/test.pdf",
            embedder=MagicMock(), force_reparse=True,
        )
        assert mock_parse.call_count == 2

    @pytest.mark.asyncio
    @patch("rag_engine.ingestion.pipeline.settings")
    @patch("rag_engine.ingestion.pipeline.create_chunks")
    @patch("rag_engine.ingestion.pipeline.generate_document_id")
    @patch("rag_engine.ingestion.pipeline.parse_pdf")
    async def test_cache_disabled_always_parses(
        self, mock_parse, mock_gen_id, mock_chunk, mock_settings, tmp_path
    ):
        from rag_engine.ingestion.pipeline import ingest_pdf

        mock_settings.parse_cache_enabled = False
        mock_settings.collection_name = "documents"
        mock_settings.parent_chunk_size = 8000
        mock_settings.chunk_size = 2000
        mock_settings.chunk_overlap = 200
        mock_gen_id.return_value = "doc123"
        mock_parse.return_value = ["Page 1 text."]
        mock_chunk.return_value = []

        client = AsyncMock()
        client.get_collections.return_value = MagicMock(collections=[])

        await ingest_pdf(client=client, file_path="/fake/test.pdf", embedder=MagicMock())
        await ingest_pdf(client=client, file_path="/fake/test.pdf", embedder=MagicMock())
        assert mock_parse.call_count == 2
