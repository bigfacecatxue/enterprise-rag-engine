"""Tests for LLM-based query expansion."""

from unittest.mock import MagicMock, patch

from rag_engine.retrieval.expander import QueryExpander


def _mock_client(response_text: str = "expanded query text") -> MagicMock:
    client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.content = [MagicMock(text=response_text)]
    client.messages.create.return_value = mock_resp
    return client


def test_expand_returns_expanded_query():
    client = _mock_client("Apple revenue net sales total revenue FY2022 annual report")
    expander = QueryExpander(client=client, api_key="sk-test", model="test-model")

    result = expander.expand("What was Apple's revenue?")

    assert result == "Apple revenue net sales total revenue FY2022 annual report"
    client.messages.create.assert_called_once()
    call_args = client.messages.create.call_args
    assert "revenue" in call_args.kwargs["messages"][0]["content"]


def test_expand_disabled_returns_original():
    client = _mock_client()
    expander = QueryExpander(client=client, api_key="sk-test", enabled=False)

    result = expander.expand("What was revenue?")

    assert result == "What was revenue?"
    client.messages.create.assert_not_called()


def test_expand_no_api_key_returns_original():
    expander = QueryExpander(api_key="", enabled=True)

    result = expander.expand("What was revenue?")

    assert result == "What was revenue?"


def test_expand_api_failure_returns_original():
    client = MagicMock()
    client.messages.create.side_effect = RuntimeError("API down")
    expander = QueryExpander(client=client, api_key="sk-test")

    result = expander.expand("What was revenue?")

    assert result == "What was revenue?"


@patch("rag_engine.retrieval.engine.expand_to_neighbours")
@patch("rag_engine.retrieval.engine.hybrid_search")
async def _run_retrieve(mock_search, mock_expand):
    """Helper: not a test, used by test below."""


def test_expand_prompt_includes_financial_context():
    """Verify the expansion prompt mentions SEC filings and component terms."""
    client = _mock_client("expanded")
    expander = QueryExpander(client=client, api_key="sk-test")

    expander.expand("What is the quick ratio?")

    call_args = client.messages.create.call_args
    prompt_text = call_args.kwargs["messages"][0]["content"]
    assert "SEC filings" in prompt_text
    assert "quick ratio" in prompt_text
