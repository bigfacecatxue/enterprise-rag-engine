"""Neighbour expansion: give each found chunk the text around it."""

from __future__ import annotations

from rag_engine.config import settings
from rag_engine.models.schemas import SearchResult
from rag_engine.store import ChunkRange, VectorStore


async def expand_to_neighbours(
    store: VectorStore,
    collection_name: str,
    results: list[SearchResult],
    radius: int | None = None,
) -> list[SearchResult]:
    """Expand each reranked child to its neighbouring children in the same doc.

    For each child at sequence_index `n` in `document_id` D, fetch siblings at
    indices `[n - radius, n + radius]`. Children belonging to the same merged
    range within the same document are concatenated in sequence order; ranges
    are ranked by the best contributing child's score (descending).

    `radius=0` is equivalent to a no-op (returns the inputs as-is).
    """
    r = settings.expand_radius if radius is None else radius
    if not results or r <= 0:
        return results

    by_doc: dict[str, list[SearchResult]] = {}
    no_doc: list[SearchResult] = []
    for res in results:
        if res.metadata.document_id:
            by_doc.setdefault(res.metadata.document_id, []).append(res)
        else:
            no_doc.append(res)

    # Merge the [n-r, n+r] windows that touch or overlap within a document.
    merged: list[tuple[ChunkRange, list[SearchResult]]] = []
    for doc_id, doc_results in by_doc.items():
        for res in sorted(doc_results, key=lambda x: x.metadata.sequence_index):
            n = res.metadata.sequence_index
            window = ChunkRange(doc_id, max(0, n - r), n + r)
            span, children = merged[-1] if merged else (None, [])
            if span and span.document_id == doc_id and window.first <= span.last + 1:
                merged[-1] = (span._replace(last=window.last), [*children, res])
            else:
                merged.append((window, [res]))

    fetched = await store.fetch_ranges(collection_name, [span for span, _ in merged])

    expanded: list[SearchResult] = []
    for (_, children), chunks in zip(merged, fetched, strict=True):
        if not chunks:
            # The lookup failed: keep the chunks we have.
            expanded.extend(children)
            continue
        best = max(children, key=lambda x: x.score)
        expanded.append(SearchResult(
            chunk_id=best.chunk_id,
            text="\n\n".join(c.text for c in chunks) or best.text,
            score=best.score,
            metadata=best.metadata.model_copy(update={
                "page_numbers": sorted({c.metadata.page_number for c in chunks}),
                "chunk_type": "parent",
                "parent_id": None,
            }),
        ))

    expanded.sort(key=lambda x: x.score, reverse=True)
    return expanded + no_doc
