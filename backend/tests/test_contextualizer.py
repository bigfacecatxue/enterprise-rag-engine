"""Tests for contextual embeddings."""

import json
from unittest.mock import MagicMock

from rag_engine.ingestion.contextualizer import (
    _chunk_hash,
    contextualize_chunks,
    load_context_cache,
    save_context_cache,
)
from rag_engine.models.schemas import Chunk, ChunkMetadata


def _make_chunk(text: str, chunk_type: str = "child", parent_id: str | None = "p1") -> Chunk:
    return Chunk(
        id=f"c_{_chunk_hash(text)[:8]}",
        text=text,
        metadata=ChunkMetadata(
            document_id="doc1",
            source_file="test.pdf",
            company_name="TestCorp",
            page_number=1,
            chunk_type=chunk_type,
            parent_id=parent_id,
        ),
    )


def _mock_client(response_text: str = "Generated context.") -> MagicMock:
    client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.content = [MagicMock(text=response_text)]
    mock_resp.usage = MagicMock(
        input_tokens=100, output_tokens=20,
        cache_read_input_tokens=80, cache_creation_input_tokens=0,
    )
    client.messages.create.return_value = mock_resp
    return client


# --- Context cache tests ---


def test_context_cache_saves_and_loads(tmp_path):
    cache_dir = str(tmp_path)
    contexts = {"hash1": "context 1", "hash2": "context 2"}
    save_context_cache(cache_dir, "doc1", contexts, "claude-sonnet-4-6")

    loaded = load_context_cache(cache_dir, "doc1", "claude-sonnet-4-6")
    assert loaded == contexts


def test_context_cache_returns_empty_on_miss(tmp_path):
    loaded = load_context_cache(str(tmp_path), "nonexistent", "claude-sonnet-4-6")
    assert loaded == {}


def test_context_cache_invalidated_on_model_change(tmp_path):
    cache_dir = str(tmp_path)
    save_context_cache(cache_dir, "doc1", {"h": "ctx"}, "old-model")

    loaded = load_context_cache(cache_dir, "doc1", "new-model")
    assert loaded == {}


# --- Contextualize chunks tests ---


def test_contextualize_prepends_context(tmp_path):
    client = _mock_client("This is a financial statement.")
    child = _make_chunk("Revenue was $1B.")
    chunks = [child]

    result = contextualize_chunks(
        chunks, "Full document text.", client=client,
        model="claude-sonnet-4-6", cache_dir=str(tmp_path),
    )

    assert len(result) == 1
    assert result[0].text.startswith("This is a financial statement.")
    assert "Revenue was $1B." in result[0].text
    client.messages.create.assert_called_once()


def test_contextualize_skips_parent_chunks(tmp_path):
    client = _mock_client("Child context.")
    parent = _make_chunk("Parent text.", chunk_type="parent", parent_id=None)
    child = _make_chunk("Child text.")
    chunks = [parent, child]

    result = contextualize_chunks(
        chunks, "Full doc.", client=client,
        model="claude-sonnet-4-6", cache_dir=str(tmp_path),
    )

    # Parent should be unchanged
    assert result[0].text == "Parent text."
    # Child should be contextualized
    assert result[1].text.startswith("Child context.")
    # Client called once for the child only
    assert client.messages.create.call_count == 1


def test_contextualize_handles_api_error(tmp_path):
    client = MagicMock()
    client.messages.create.side_effect = RuntimeError("API down")
    child = _make_chunk("Revenue was $1B.")
    chunks = [child]

    result = contextualize_chunks(
        chunks, "Full doc.", client=client,
        model="claude-sonnet-4-6", cache_dir=str(tmp_path),
    )

    # Original text preserved on error
    assert result[0].text == "Revenue was $1B."


def test_contextualize_uses_prompt_caching(tmp_path):
    client = _mock_client("Context.")
    child = _make_chunk("Revenue was $1B.")

    contextualize_chunks(
        [child], "Full doc.", client=client,
        model="claude-sonnet-4-6", cache_dir=str(tmp_path),
    )

    call_args = client.messages.create.call_args
    messages = call_args.kwargs["messages"]
    doc_block = messages[0]["content"][0]
    assert doc_block["cache_control"] == {"type": "ephemeral"}


def test_context_cache_hit_skips_api_call(tmp_path):
    cache_dir = str(tmp_path)
    child = _make_chunk("Revenue was $1B.")
    h = _chunk_hash("Revenue was $1B.")

    # Pre-populate cache
    save_context_cache(cache_dir, "doc1", {h: "Cached context."}, "claude-sonnet-4-6")

    client = _mock_client("Should not be called.")
    result = contextualize_chunks(
        [child], "Full doc.", client=client,
        model="claude-sonnet-4-6", cache_dir=cache_dir,
    )

    # Should use cached context, no API call
    client.messages.create.assert_not_called()
    assert result[0].text.startswith("Cached context.")
    assert "Revenue was $1B." in result[0].text
