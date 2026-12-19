"""LLM answer generation using the Claude API."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from rag_engine.config import settings

if TYPE_CHECKING:
    from anthropic import Anthropic

    from rag_engine.models.schemas import SearchResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a financial research assistant. Answer questions about company financial \
documents (SEC filings) based ONLY on the provided context.

RULES:
1. Use ONLY information from the context sources. No prior knowledge.
2. If context is insufficient, say: \
"I cannot answer this question based on the available documents."
3. Cite sources using [1], [2], etc. immediately after each claim.
4. Be precise with numbers, dates, and financial figures.
5. Keep answers concise and focused."""


def format_context(sources: list[SearchResult]) -> str:
    """Format retrieved sources into numbered context blocks for the LLM."""
    if not sources:
        return ""
    blocks: list[str] = []
    for i, src in enumerate(sources, 1):
        meta = src.metadata
        header = f"[{i}] (Source: {meta.source_file}, Page: {meta.page_label}"
        if meta.company_name:
            header += f", Company: {meta.company_name}"
        header += ")"
        blocks.append(f"{header}\n{src.text}")
    return "\n\n".join(blocks)


def build_user_message(query: str, sources: list[SearchResult]) -> str:
    """Build the user message with context and question."""
    context = format_context(sources)
    return f"CONTEXT SOURCES:\n\n{context}\n\nQUESTION: {query}"


class AnswerGenerator:
    """Generates answers using the Claude API. Falls back to placeholder if unavailable."""

    def __init__(
        self,
        client: Anthropic | None = None,
        api_key: str = "",
        model: str = "",
        max_tokens: int = 0,
        temperature: float | None = None,
        raise_on_error: bool = False,
    ) -> None:
        self._client = client
        self._api_key = api_key or settings.anthropic_api_key
        self._model = model or settings.llm_model
        self._max_tokens = max_tokens or settings.llm_max_tokens
        self._temperature = temperature if temperature is not None else settings.llm_temperature
        # Evals set this: a fallback answer must not be scored as a real one.
        self._raise_on_error = raise_on_error

    @property
    def client(self) -> Anthropic | None:
        """Lazy-load the Anthropic client."""
        if self._client is None and self._api_key:
            try:
                from anthropic import Anthropic

                self._client = Anthropic(api_key=self._api_key)
            except ImportError:
                logger.warning("anthropic package not installed; using placeholder answers")
        return self._client

    async def generate(self, query: str, sources: list[SearchResult]) -> str:
        """Generate an answer from retrieved sources using Claude.

        Falls back to top chunk text if:
        - No API key configured
        - anthropic package not installed
        - API call fails
        """
        fallback = sources[0].text if sources else "No results found."

        if not self._api_key:
            return fallback

        client = self.client
        if client is None:
            return fallback

        user_message = build_user_message(query, sources)

        try:
            response = client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )
            return response.content[0].text
        except Exception:
            if self._raise_on_error:
                raise
            logger.warning("Claude API call failed; returning placeholder answer", exc_info=True)
            return fallback

    async def generate_stream(
        self, query: str, sources: list[SearchResult]
    ) -> AsyncIterator[str]:
        """Stream answer token-by-token from Claude.

        Falls back to yielding a single chunk with the top source text if
        the API key is missing, the anthropic package is unavailable, or the
        API call fails.
        """
        fallback = sources[0].text if sources else "No results found."

        if not self._api_key:
            yield fallback
            return

        client = self.client
        if client is None:
            yield fallback
            return

        user_message = build_user_message(query, sources)

        queue: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _run_stream() -> None:
            try:
                with client.messages.stream(
                    model=self._model,
                    max_tokens=self._max_tokens,
                    temperature=self._temperature,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_message}],
                ) as stream:
                    for text in stream.text_stream:
                        loop.call_soon_threadsafe(queue.put_nowait, text)
            except Exception:
                logger.warning("Claude streaming failed; returning fallback", exc_info=True)
                loop.call_soon_threadsafe(queue.put_nowait, fallback)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        thread = threading.Thread(target=_run_stream, daemon=True)
        thread.start()

        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            yield chunk
