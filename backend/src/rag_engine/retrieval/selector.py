"""Choose which of a company's filings a question is about, with Claude."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from rag_engine.config import settings
from rag_engine.ingestion.filing import describe_filing

if TYPE_CHECKING:
    from anthropic import Anthropic

    from rag_engine.models.schemas import ChunkMetadata

logger = logging.getLogger(__name__)

SELECTION_PROMPT = """\
Pick which of a company's SEC filings to search to answer a question.

Filings of {company}:
{filings}

Question: {question}

Return the numbers of every filing that could reasonably hold the answer. \
An annual report (10-K) also shows the previous one or two years, so if the exact \
year has no filing, pick the closest later one. Companies number fiscal years \
differently: FY2023 can mean a year that ended anywhere from January 2023 to early \
2024, so check the dates. Prefer one filing when the question clearly points to it. \
Return an empty list if the question does not say enough to choose."""

SCHEMA = {
    "type": "object",
    "properties": {"filings": {"type": "array", "items": {"type": "integer"}}},
    "required": ["filings"],
    "additionalProperties": False,
}


class FilingSelector:
    """Picks the filings worth searching first, by document ID.

    Returns no picks (search everything) if disabled, without an API key, on
    failure, or when the question doesn't point anywhere.
    """

    def __init__(
        self,
        client: Anthropic | None = None,
        api_key: str | None = None,
        model: str = "",
        max_tokens: int = 0,
        enabled: bool | None = None,
        raise_on_error: bool = False,
    ) -> None:
        self._client = client
        # None falls back to settings; "" means no key, so no selection.
        self._api_key = settings.anthropic_api_key if api_key is None else api_key
        self._model = model or settings.filing_selection_model
        self._max_tokens = max_tokens or settings.filing_selection_max_tokens
        self._enabled = settings.filing_selection_enabled if enabled is None else enabled
        # Evals set this: quietly searching everything would skew the results.
        self._raise_on_error = raise_on_error

    @property
    def enabled(self) -> bool:
        return self._enabled and bool(self._api_key)

    @property
    def client(self) -> Anthropic | None:
        if self._client is None and self._api_key:
            try:
                from anthropic import Anthropic

                self._client = Anthropic(api_key=self._api_key)
            except ImportError:
                logger.warning("anthropic package not installed; skipping filing selection")
        return self._client

    def select(self, question: str, filings: list[ChunkMetadata]) -> list[str]:
        """Document IDs of the picked filings, or [] to search all of them."""
        if not self.enabled or len(filings) < 2 or self.client is None:
            return []

        listed = sorted(
            filings,
            key=lambda f: (f.fiscal_year or 0, f.filing_type, _describe(f)),
        )
        prompt = SELECTION_PROMPT.format(
            company=listed[0].company_name,
            filings="\n".join(f"{n}. {_describe(f)}" for n, f in enumerate(listed, 1)),
            question=question,
        )
        try:
            response = self.client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                messages=[{"role": "user", "content": prompt}],
                output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
            )
            if getattr(response, "stop_reason", None) == "refusal":
                return []
            text = next(b.text for b in response.content if b.type == "text")
            numbers = json.loads(text)["filings"]
        except Exception:
            if self._raise_on_error:
                raise
            logger.warning("Filing selection failed; searching all filings", exc_info=True)
            return []

        valid = [n for n in dict.fromkeys(numbers) if 0 < n <= len(listed)]
        picked = [listed[n - 1].document_id for n in valid]
        logger.debug("Filings picked for %r: %s", question, picked)
        # Every filing picked is the same as no preference.
        return [] if len(picked) == len(listed) else picked


def _describe(filing: ChunkMetadata) -> str:
    return describe_filing(filing.filing_type, filing.fiscal_year, filing.period_end)
