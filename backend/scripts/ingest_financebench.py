"""Ingest every FinanceBench PDF into a Qdrant collection.

Safe to rerun: documents already fully ingested are skipped.

Usage:
    python scripts/ingest_financebench.py <collection_name>
    EMBEDDING_MODEL=voyage-4-large python scripts/ingest_financebench.py <collection_name>
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import fitz
from qdrant_client import AsyncQdrantClient, models

from rag_engine.config import settings
from rag_engine.eval.runner import load_dataset
from rag_engine.ingestion.cache import load_cached_texts
from rag_engine.ingestion.chunker import create_chunks
from rag_engine.ingestion.embedder import Embedder
from rag_engine.ingestion.filing import detect_filing
from rag_engine.ingestion.parser import generate_document_id
from rag_engine.ingestion.pipeline import ingest_pdf
from rag_engine.store import QdrantStore


async def main(collection: str) -> None:
    data_dir = Path(settings.eval_data_path)
    items = load_dataset(data_dir / "financebench.json")
    companies = {item.source_doc: item.company for item in items}

    client = AsyncQdrantClient(
        host=settings.qdrant_host, port=settings.qdrant_port, timeout=60
    )
    embedder = Embedder()
    store = QdrantStore(client, embedder)
    await store.ensure_collection(collection, embedder.dense_dim)

    for n, (doc, company) in enumerate(sorted(companies.items()), 1):
        path = str(data_dir / "pdfs" / doc)
        doc_id = generate_document_id(path, company)
        cached = load_cached_texts(settings.parse_cache_dir, doc_id)
        with fitz.open(path) as pdf:
            # Older caches dropped blank pages, which shifts page numbers.
            stale = cached is not None and len(cached) != len(pdf)
        if stale:
            (Path(settings.parse_cache_dir) / f"{doc_id}.json").unlink()
        elif cached is not None:
            expected = len(create_chunks(
                cached, doc_id, path, company,
                child_chunk_size=settings.chunk_size,
                child_chunk_overlap=settings.chunk_overlap,
            ))
            this_doc = models.Filter(must=[
                models.FieldCondition(
                    key="document_id", match=models.MatchValue(value=doc_id)
                ),
            ])
            stored = await client.count(collection, count_filter=this_doc)
            if stored.count == expected:
                # Collections made before these fields existed need no re-embedding.
                filing = detect_filing(cached)
                period_end = filing.period_end.isoformat() if filing.period_end else None
                await client.set_payload(
                    collection,
                    {
                        "filing_type": filing.filing_type,
                        "fiscal_year": filing.fiscal_year,
                        "period_end": period_end,
                    },
                    points=this_doc,
                )
                print(f"[{n}/{len(companies)}] {doc}: already ingested", flush=True)
                continue

        start = time.perf_counter()
        _, chunks = await ingest_pdf(store, path, company, collection, embedder)
        note = ", re-parsed" if stale else ""
        print(
            f"[{n}/{len(companies)}] {doc}: {chunks} chunks in "
            f"{time.perf_counter() - start:.0f}s{note}",
            flush=True,
        )
    await client.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    asyncio.run(main(sys.argv[1]))
