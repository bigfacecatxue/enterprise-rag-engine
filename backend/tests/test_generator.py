"""Tests for LLM answer generation."""

from unittest.mock import MagicMock, patch

import pytest

from rag_engine.llm.generator import (
    SYSTEM_PROMPT,
    AnswerGenerator,
    build_user_message,
    format_context,
)
from rag_engine.models.schemas import ChunkMetadata, SearchResult


def _make_result(chunk_id: str, text: str, source_file: str = "annual.pdf",
                 page: int = 1, company: str = "ACME") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        score=0.9,
        metadata=ChunkMetadata(
            document_id="doc1",
            source_file=source_file,
            page_number=page,
            company_name=company,
        ),
    )


# --- format_context tests ---


def test_format_context_single_source():
    sources = [_make_result("c1", "Revenue was $1B.", "10k.pdf", 42, "ACME")]
    result = format_context(sources)
    assert "[1]" in result
    assert "Source: 10k.pdf" in result
    assert "Page: 42" in result
    assert "Company: ACME" in result
    assert "Revenue was $1B." in result


def test_format_context_multiple_sources():
    sources = [
        _make_result("c1", "Revenue was $1B.", "10k.pdf", 42),
        _make_result("c2", "Net income was $200M.", "10k.pdf", 43),
    ]
    result = format_context(sources)
    assert "[1]" in result
    assert "[2]" in result
    assert "Revenue was $1B." in result
    assert "Net income was $200M." in result


def test_format_context_empty():
    assert format_context([]) == ""


def test_format_context_no_company():
    sources = [_make_result("c1", "Some text.", company="")]
    result = format_context(sources)
    assert "Company:" not in result


# --- build_user_message tests ---


def test_build_user_message():
    sources = [_make_result("c1", "Revenue was $1B.")]
    msg = build_user_message("What was revenue?", sources)
    assert "CONTEXT SOURCES:" in msg
    assert "QUESTION: What was revenue?" in msg
    assert "Revenue was $1B." in msg


# --- AnswerGenerator tests ---


@pytest.mark.asyncio
@patch("rag_engine.llm.generator.settings")
async def test_generate_no_api_key_returns_fallback(mock_settings):
    """Without API key, should return top chunk text."""
    mock_settings.anthropic_api_key = ""
    gen = AnswerGenerator(api_key="")
    sources = [_make_result("c1", "Revenue was $1B.")]
    answer = await gen.generate("What was revenue?", sources)
    assert answer == "Revenue was $1B."


@pytest.mark.asyncio
@patch("rag_engine.llm.generator.settings")
async def test_generate_no_api_key_no_sources(mock_settings):
    """Without API key and no sources, should return 'No results found.'."""
    mock_settings.anthropic_api_key = ""
    gen = AnswerGenerator(api_key="")
    answer = await gen.generate("Unknown?", [])
    assert answer == "No results found."


@pytest.mark.asyncio
async def test_generate_calls_claude_api():
    """With API key and mock client, should call Claude and return response."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="Revenue was $1B for FY2024 [1].")]
    mock_client.messages.create.return_value = mock_response

    gen = AnswerGenerator(client=mock_client, api_key="sk-test")
    sources = [_make_result("c1", "Revenue was $1B.")]
    answer = await gen.generate("What was revenue?", sources)

    assert answer == "Revenue was $1B for FY2024 [1]."
    mock_client.messages.create.assert_called_once()
    call_kwargs = mock_client.messages.create.call_args.kwargs
    assert call_kwargs["system"] == SYSTEM_PROMPT
    assert "QUESTION: What was revenue?" in call_kwargs["messages"][0]["content"]


@pytest.mark.asyncio
async def test_generate_api_error_returns_fallback():
    """On API error, should log warning and return fallback."""
    mock_client = MagicMock()
    mock_client.messages.create.side_effect = RuntimeError("API down")

    gen = AnswerGenerator(client=mock_client, api_key="sk-test")
    sources = [_make_result("c1", "Revenue was $1B.")]
    answer = await gen.generate("What was revenue?", sources)

    assert answer == "Revenue was $1B."


@pytest.mark.asyncio
async def test_generate_parameter_overrides():
    """Constructor overrides should be passed to the API call."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="Answer.")]
    mock_client.messages.create.return_value = mock_response

    gen = AnswerGenerator(
        client=mock_client,
        api_key="sk-test",
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        temperature=0.5,
    )
    sources = [_make_result("c1", "Text.")]
    await gen.generate("Q?", sources)

    call_kwargs = mock_client.messages.create.call_args.kwargs
    assert call_kwargs["model"] == "claude-haiku-4-5-20251001"
    assert call_kwargs["max_tokens"] == 512
    assert call_kwargs["temperature"] == 0.5


@pytest.mark.asyncio
async def test_generate_injected_client_skips_lazy_init():
    """When a client is injected via constructor, lazy init is skipped."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="Answer.")]
    mock_client.messages.create.return_value = mock_response

    gen = AnswerGenerator(client=mock_client, api_key="sk-test")
    # Client is already set, no lazy init needed
    assert gen.client is mock_client
    sources = [_make_result("c1", "Text.")]
    await gen.generate("Q?", sources)
    mock_client.messages.create.assert_called_once()
