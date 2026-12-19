"""LLM-based query expansion for bridging financial vocabulary gaps."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from rag_engine.config import settings

if TYPE_CHECKING:
    from anthropic import Anthropic

logger = logging.getLogger(__name__)

EXPANSION_PROMPT = """\
You are a financial document search assistant. Given a user question about \
financial documents, rewrite it as an expanded search query that includes:
1. The original question terms
2. Component financial line items that appear in SEC filings (e.g., "quick ratio" \
→ "current assets", "current liabilities", "inventory")
3. Synonyms commonly used in SEC filings (e.g., "revenue" → "net sales", \
"total revenue")

Return ONLY the expanded query text, nothing else. Keep it under 100 words."""


class QueryExpander:
    """Expands queries with financial component terms via Claude Haiku.

    Falls back to the original query if disabled, no API key, or API failure.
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
        # Distinguish "not provided" (None → fall back to settings) from
        # "explicitly empty" ("" → no key, expansion is skipped).
        self._api_key = settings.anthropic_api_key if api_key is None else api_key
        self._model = model or settings.query_expansion_model
        self._max_tokens = max_tokens or settings.query_expansion_max_tokens
        self._enabled = enabled if enabled is not None else settings.query_expansion_enabled
        # Evals set this: silently skipping expansion would skew the results.
        self._raise_on_error = raise_on_error

    @property
    def client(self) -> Anthropic | None:
        """Lazy-load the Anthropic client."""
        if self._client is None and self._api_key:
            try:
                from anthropic import Anthropic

                self._client = Anthropic(api_key=self._api_key)
            except ImportError:
                logger.warning("anthropic package not installed; skipping query expansion")
        return self._client

    def expand(self, query: str) -> str:
        """Expand a query with financial component terms and synonyms.

        Returns the expanded query string, or the original query on
        failure/disabled/no API key.
        """
        if not self._enabled:
            return query

        if not self._api_key:
            return query

        client = self.client
        if client is None:
            return query

        try:
            response = client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                temperature=0.0,
                messages=[
                    {
                        "role": "user",
                        "content": f"{EXPANSION_PROMPT}\n\nQuestion: {query}",
                    },
                ],
            )
            expanded = response.content[0].text.strip()
            logger.debug("Query expanded: %r → %r", query, expanded)
            return expanded
        except Exception:
            if self._raise_on_error:
                raise
            logger.warning("Query expansion failed; using original query", exc_info=True)
            return query
