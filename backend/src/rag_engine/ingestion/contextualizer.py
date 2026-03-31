"""Contextual embeddings: enrich chunks with document-level context via Claude."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING

from rag_engine.config import settings

if TYPE_CHECKING:
    from anthropic import Anthropic

    from rag_engine.models.schemas import Chunk

logger = logging.getLogger(__name__)

DOCUMENT_CONTEXT_PROMPT = """\
<document>
{doc_content}
</document>"""

CHUNK_CONTEXT_PROMPT = """\
Here is the chunk we want to situate within the whole document:
<chunk>
{chunk_content}
</chunk>

Please give a short succinct context to situate this chunk within the overall document \
for the purposes of improving search retrieval of the chunk.
Answer only with the succinct context and nothing else."""


def _chunk_hash(text: str) -> str:
    """Deterministic hash of chunk text for cache keying."""
    return hashlib.md5(text.encode()).hexdigest()


# --- Context cache ---


def load_context_cache(
    cache_dir: str, document_id: str, model: str
) -> dict[str, str]:
    """Load cached contexts for a document. Returns hash→context map.

    Returns empty dict on miss, error, or model mismatch.
    """
    cache_path = Path(cache_dir) / f"{document_id}.json"
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("model") != model:
            logger.info(
                "Context cache model mismatch for %s (cached=%s, current=%s), regenerating",
                document_id,
                data.get("model"),
                model,
            )
            return {}
        return data.get("contexts", {})
    except Exception:
        logger.warning("Failed to load context cache for %s", document_id, exc_info=True)
        return {}


def save_context_cache(
    cache_dir: str, document_id: str, contexts: dict[str, str], model: str
) -> None:
    """Persist generated contexts to disk."""
    try:
        cache_path = Path(cache_dir) / f"{document_id}.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "document_id": document_id,
            "model": model,
            "contexts": contexts,
        }
        cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        logger.debug("Saved context cache: %s (%d contexts)", document_id, len(contexts))
    except Exception:
        logger.warning("Failed to save context cache for %s", document_id, exc_info=True)


# --- Core contextualizer ---


def _generate_context(
    client: Anthropic,
    doc_content: str,
    chunk_content: str,
    model: str = "",
    max_tokens: int = 0,
    retries: int = 2,
) -> tuple[str, dict[str, int]]:
    """Call Claude to generate context for a single chunk.

    Retries transient failures with exponential backoff.
    Returns (context_text, token_usage_dict).
    """
    import time

    model = model or settings.contextual_model
    max_tokens = max_tokens or settings.contextual_max_tokens

    for attempt in range(retries + 1):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=0.0,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": DOCUMENT_CONTEXT_PROMPT.format(doc_content=doc_content),
                                "cache_control": {"type": "ephemeral"},
                            },
                            {
                                "type": "text",
                                "text": CHUNK_CONTEXT_PROMPT.format(chunk_content=chunk_content),
                            },
                        ],
                    },
                ],
            )
            usage = response.usage
            token_usage = {
                "input": usage.input_tokens,
                "output": usage.output_tokens,
                "cache_read": getattr(usage, "cache_read_input_tokens", 0) or 0,
                "cache_creation": getattr(usage, "cache_creation_input_tokens", 0) or 0,
            }
            return response.content[0].text, token_usage
        except Exception:
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise


def contextualize_chunks(
    chunks: list[Chunk],
    full_text: str,
    client: Anthropic | None = None,
    api_key: str = "",
    model: str = "",
    max_tokens: int = 0,
    max_threads: int = 0,
    cache_dir: str = "",
) -> list[Chunk]:
    """Enrich child chunks with document-level context from Claude.

    For each child chunk, generates a short context description and prepends
    it to the chunk text. Parent chunks are left unchanged (they're used for
    context expansion, not direct search).

    Uses a disk cache to avoid regenerating contexts on re-ingestion.
    """
    if not chunks:
        return chunks

    api_key = api_key or settings.anthropic_api_key
    model = model or settings.contextual_model
    max_tokens = max_tokens or settings.contextual_max_tokens
    max_threads = max_threads or settings.contextual_threads
    cache_dir = cache_dir or settings.context_cache_dir

    if client is None:
        if not api_key:
            logger.warning("No API key for contextual embeddings, skipping")
            return chunks
        from anthropic import Anthropic

        client = Anthropic(api_key=api_key)

    # Separate child chunks (to contextualize) from parents (keep as-is)
    child_indices = [i for i, c in enumerate(chunks) if c.metadata.chunk_type == "child"]
    if not child_indices:
        return chunks

    # Load existing cache
    document_id = chunks[0].metadata.document_id
    cached_contexts = load_context_cache(cache_dir, document_id, model)
    cache_hits = 0

    # Identify which chunks need generation
    to_generate: list[tuple[int, str, str]] = []  # (index, hash, chunk_text)
    for idx in child_indices:
        chunk = chunks[idx]
        h = _chunk_hash(chunk.text)
        if h in cached_contexts:
            cache_hits += 1
        else:
            to_generate.append((idx, h, chunk.text))

    logger.info(
        "Contextualizing %d child chunks for %s (cache hits: %d, to generate: %d)",
        len(child_indices),
        document_id,
        cache_hits,
        len(to_generate),
    )

    # Generate missing contexts in parallel
    if to_generate:
        token_counts = {"input": 0, "output": 0, "cache_read": 0, "cache_creation": 0}
        lock = threading.Lock()

        def _process(idx: int, h: str, chunk_text: str) -> tuple[str, str]:
            try:
                context, usage = _generate_context(
                    client, full_text, chunk_text, model=model, max_tokens=max_tokens
                )
                with lock:
                    for k in token_counts:
                        token_counts[k] += usage.get(k, 0)
                return h, context
            except Exception:
                logger.warning("Failed to generate context for chunk %d, keeping original", idx)
                return h, ""

        with ThreadPoolExecutor(max_workers=max_threads) as executor:
            futures = {
                executor.submit(_process, idx, h, text): (idx, h)
                for idx, h, text in to_generate
            }
            for future in as_completed(futures):
                h, context = future.result()
                if context:
                    cached_contexts[h] = context

        # Log token usage summary for cost monitoring
        logger.info(
            "Token usage for %s: input=%d, output=%d, cache_read=%d, cache_creation=%d",
            document_id,
            token_counts["input"],
            token_counts["output"],
            token_counts["cache_read"],
            token_counts["cache_creation"],
        )
        if token_counts["cache_read"] == 0 and len(to_generate) > 1:
            logger.warning(
                "⚠ No cache reads detected for %s (%d chunks). "
                "Prompt caching may not be activating — the document prefix may be "
                "under the 2048-token minimum required by the model.",
                document_id,
                len(to_generate),
            )

        # Save updated cache
        save_context_cache(cache_dir, document_id, cached_contexts, model)

    # Apply contexts to chunks
    contextualized = 0
    for idx in child_indices:
        chunk = chunks[idx]
        h = _chunk_hash(chunk.text)
        context = cached_contexts.get(h, "")
        if context:
            chunk.text = f"{context}\n\n{chunk.text}"
            contextualized += 1

    logger.info(
        "Contextualized %d/%d child chunks for %s",
        contextualized,
        len(child_indices),
        document_id,
    )
    return chunks
