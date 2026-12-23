"""Tests for choosing which filings to search."""

import json
from datetime import date
from unittest.mock import MagicMock

from rag_engine.models.schemas import ChunkMetadata
from rag_engine.retrieval.selector import FilingSelector

FILINGS = [
    ChunkMetadata(document_id="k23", source_file="k23.pdf", company_name="ACME",
                  filing_type="10-K", fiscal_year=2023, period_end=date(2023, 1, 28)),
    ChunkMetadata(document_id="e22", source_file="e22.pdf", company_name="ACME",
                  filing_type="earnings", fiscal_year=2022, period_end=date(2023, 1, 28)),
    ChunkMetadata(document_id="k21", source_file="k21.pdf", company_name="ACME",
                  filing_type="10-K", fiscal_year=2021, period_end=date(2021, 1, 30)),
]


def _client(reply, stop_reason="end_turn"):
    client = MagicMock()
    client.messages.create.return_value = MagicMock(
        stop_reason=stop_reason,
        content=[MagicMock(type="thinking"), MagicMock(type="text", text=json.dumps(reply))],
    )
    return client


def test_lists_filings_oldest_first_and_returns_picked_ids():
    client = _client({"filings": [3, 3, 9]})
    selector = FilingSelector(client=client, api_key="k", model="m")

    picked = selector.select("Why did SG&A fall in FY2022?", FILINGS)

    assert picked == ["k23"]  # duplicates and numbers out of range are dropped
    prompt = client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert "Filings of ACME:\n1. 10-K (annual report), period ended January 30, 2021\n" in prompt
    assert "2. Earnings release, headline year 2022, period ended January 28, 2023" in prompt
    assert "Question: Why did SG&A fall in FY2022?" in prompt


def test_no_preference_when_everything_or_nothing_is_picked():
    for reply in ({"filings": [1, 2, 3]}, {"filings": []}):
        assert FilingSelector(client=_client(reply), api_key="k").select("Q?", FILINGS) == []


def test_no_call_without_a_choice_key_or_success():
    client = _client({"filings": [1]})
    assert FilingSelector(client=client, api_key="k").select("Q?", FILINGS[:1]) == []
    assert FilingSelector(client=client, api_key="").select("Q?", FILINGS) == []
    assert FilingSelector(client=client, api_key="k", enabled=False).select("Q?", FILINGS) == []
    client.messages.create.assert_not_called()

    refused = _client({"filings": [1]}, stop_reason="refusal")
    assert FilingSelector(client=refused, api_key="k").select("Q?", FILINGS) == []

    broken = MagicMock()
    broken.messages.create.side_effect = RuntimeError("down")
    assert FilingSelector(client=broken, api_key="k").select("Q?", FILINGS) == []
