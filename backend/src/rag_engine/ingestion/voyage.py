"""Voyage AI embeddings and reranking, within the account's free token allowance."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import httpx

from rag_engine.config import settings

logger = logging.getLogger(__name__)

API_URL = "https://api.voyageai.com/v1"
DIMENSION = 1024  # default output size of the voyage-4 series

# voyage-4-large accepts 120K tokens and 1,000 texts per request. Number-heavy
# filings can run close to 2 characters per token, so size requests for that.
MAX_REQUEST_CHARS = 200_000
MAX_REQUEST_TEXTS = 1_000
MIN_CHARS_PER_TOKEN = 2

MAX_RETRIES = 8
MAX_WAIT_SECONDS = 60.0


class VoyageError(RuntimeError):
    """Voyage could not embed the texts."""


class FreeAllowanceError(VoyageError):
    """The request could exceed the free token budget, so it was not sent."""


class _TokenRateError(VoyageError):
    """Still rate limited after waiting; a smaller request may get through."""


class _VoyageClient:
    """Shared by the Voyage endpoints: retries, and staying in the free allowance.

    Tokens used are recorded per model in a local file, and requests stop before
    they could pass `token_budget`. The file only knows about usage from this
    project: lower the budget if the account is also used elsewhere.
    """

    def __init__(
        self,
        model: str,
        api_key: str = "",
        token_budget: int = 0,
        usage_file: str | Path = "",
        http: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key or settings.voyage_api_key
        self._budget = token_budget or settings.voyage_token_budget
        self._usage_file = Path(usage_file or settings.voyage_usage_file)
        self._http = http or httpx.Client(timeout=120.0)
        if not self._api_key:
            raise VoyageError("VOYAGE_API_KEY is not set; add it to backend/.env")

    def _post(self, endpoint: str, body: dict, chars: int, can_split: bool = False) -> list[dict]:
        """Send a request of `chars` billable characters; return its `data` items."""
        self._check_budget(chars)
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = self._http.post(
                    f"{API_URL}/{endpoint}",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    # truncation: fail loudly instead of silently dropping long text.
                    json={**body, "model": self._model, "truncation": False},
                )
            except httpx.TransportError as exc:
                failure, retry_after = repr(exc), None
            else:
                if response.status_code == 200:
                    data = response.json()
                    self._record_usage(data["usage"]["total_tokens"])
                    return data["data"]
                failure = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code != 429 and response.status_code < 500:
                    raise VoyageError(failure)
                retry_after = response.headers.get("retry-after")
                if response.status_code == 429 and attempt >= 2 and can_split:
                    raise _TokenRateError(failure)
            if attempt < MAX_RETRIES:
                wait = min(MAX_WAIT_SECONDS, 5.0 * 2**attempt)
                if retry_after and retry_after.isdigit():
                    wait = min(MAX_WAIT_SECONDS, float(retry_after))
                logger.warning("Voyage: %s; retrying in %.0fs", failure, wait)
                time.sleep(wait)
        raise VoyageError(f"Gave up after {MAX_RETRIES} retries: {failure}")

    def _usage(self) -> dict[str, int]:
        if not self._usage_file.exists():
            return {}
        return json.loads(self._usage_file.read_text())

    def _check_budget(self, chars: int) -> None:
        used = self._usage().get(self._model, 0)
        worst_case = chars // MIN_CHARS_PER_TOKEN
        if used + worst_case > self._budget:
            raise FreeAllowanceError(
                f"{self._model} has used {used:,} tokens; this request could pass the "
                f"budget of {self._budget:,}. Nothing was sent."
            )

    def _record_usage(self, tokens: int) -> None:
        usage = self._usage()
        usage[self._model] = usage.get(self._model, 0) + tokens
        tmp = self._usage_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(usage, indent=2))
        tmp.replace(self._usage_file)


class VoyageEmbeddings(_VoyageClient):
    """Minimal client for the Voyage embeddings endpoint."""

    def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        """Embed texts in order. `input_type` is "document" or "query"."""
        vectors: list[list[float]] = []
        batch: list[str] = []
        size = 0
        for text in texts:
            if batch and (
                size + len(text) > MAX_REQUEST_CHARS or len(batch) == MAX_REQUEST_TEXTS
            ):
                vectors += self._embed_batch(batch, input_type)
                batch, size = [], 0
            batch.append(text)
            size += len(text)
        if batch:
            vectors += self._embed_batch(batch, input_type)
        return vectors

    def _embed_batch(self, texts: list[str], input_type: str) -> list[list[float]]:
        try:
            data = self._post(
                "embeddings",
                {"input": texts, "input_type": input_type},
                chars=sum(map(len, texts)),
                can_split=len(texts) > 1,
            )
        except _TokenRateError:
            # One request may be larger than the per-minute token limit of a
            # small account, in which case waiting alone never helps.
            half = len(texts) // 2
            return self._embed_batch(texts[:half], input_type) + self._embed_batch(
                texts[half:], input_type
            )
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]


class VoyageReranker(_VoyageClient):
    """Minimal client for the Voyage rerank endpoint."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Relevance of each document to the query, in the order given."""
        data = self._post(
            "rerank",
            {"query": query, "documents": documents},
            # The query is billed once per document.
            chars=len(query) * len(documents) + sum(map(len, documents)),
        )
        return [d["relevance_score"] for d in sorted(data, key=lambda d: d["index"])]
