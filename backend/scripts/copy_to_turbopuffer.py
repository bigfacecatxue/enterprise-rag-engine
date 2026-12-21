"""Copy a Qdrant collection to turbopuffer without embedding it again.

    .venv/bin/python scripts/copy_to_turbopuffer.py financebench_voyage4

Reads Qdrant, never changes it. Safe to repeat: chunks keep their IDs, so a second
run overwrites the first. Ends by reading everything back and comparing.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any

from qdrant_client import AsyncQdrantClient
from turbopuffer import AsyncTurbopuffer

from rag_engine.config import settings
from rag_engine.ingestion.embedder import strip_markdown_for_embedding
from rag_engine.models.schemas import Chunk
from rag_engine.store import _TURBOPUFFER_FIELDS, TurbopufferStore, _to_fields, _to_metadata

BATCH = 500
UPLOADS_AT_ONCE = 4
VECTOR_CHECK_EVERY = 20  # compare the vector of one chunk in this many


async def copy(collection: str) -> bool:
    qdrant = AsyncQdrantClient(
        host=settings.qdrant_host, port=settings.qdrant_port, timeout=60
    )
    client = AsyncTurbopuffer(
        api_key=settings.turbopuffer_api_key, region=settings.turbopuffer_region
    )
    store = TurbopufferStore(client)
    sent: dict[str, dict[str, Any]] = {}
    sample: dict[str, list[float]] = {}
    slots = asyncio.Semaphore(UPLOADS_AT_ONCE)

    async def upload(chunks: list[Chunk], vectors: list[list[float]]) -> None:
        async with slots:
            # The keyword text the ingestion pipeline makes.
            texts = [strip_markdown_for_embedding(c.text) for c in chunks]
            await store.upsert(collection, chunks, texts, vectors)
            print(f"  uploaded {len(chunks)}", flush=True)

    try:
        started = time.perf_counter()
        info = await qdrant.get_collection(collection)
        await store.ensure_collection(
            collection, info.config.params.vectors["dense"].size  # type: ignore[index]
        )
        async with asyncio.TaskGroup() as uploads:
            offset = None
            while True:
                points, offset = await qdrant.scroll(
                    collection, limit=BATCH, offset=offset, with_vectors=["dense"]
                )
                chunks = [
                    Chunk(id=str(p.id), text=p.payload["text"], metadata=_to_metadata(p.payload))
                    for p in points if p.payload
                ]
                vectors: list[Any] = [p.vector["dense"] for p in points]  # type: ignore[index,call-overload]
                for chunk, vector in zip(chunks, vectors, strict=True):
                    if len(sent) % VECTOR_CHECK_EVERY == 0:
                        sample[chunk.id] = vector
                    sent[chunk.id] = _to_fields(chunk)
                uploads.create_task(upload(chunks, vectors))
                if offset is None:
                    break
        print(f"Copied {len(sent)} chunks in {time.perf_counter() - started:.0f}s")

        # Read everything back.
        namespace = client.namespace(collection)
        stored: dict[str, dict[str, Any]] = {}
        after = "00000000-0000-0000-0000-000000000000"
        while True:
            page = await namespace.query(
                rank_by=("id", "asc"), limit=2000, filters=("id", "Gt", after),
                include_attributes=list(_TURBOPUFFER_FIELDS),
            )
            rows: list[Any] = page.raw_rows or []
            if not rows:
                break
            stored |= {r["id"]: {f: r.get(f) for f in _TURBOPUFFER_FIELDS} for r in rows}
            after = rows[-1]["id"]
        ids = list(sample)
        wrong_vectors = 0
        for i in range(0, len(ids), BATCH):
            page = await namespace.query(
                rank_by=("id", "asc"), limit=BATCH, include_attributes=["vector"],
                filters=("id", "In", ids[i : i + BATCH]),
            )
            sampled: list[Any] = page.raw_rows or []
            found = {r["id"]: r["vector"] for r in sampled}
            wrong_vectors += sum(found.get(x) != sample[x] for x in ids[i : i + BATCH])
        in_qdrant = (await qdrant.count(collection)).count
        wrong_fields = sum(stored.get(i) != fields for i, fields in sent.items())
    finally:
        await qdrant.close()
        await store.close()

    print(f"Chunks: {in_qdrant} in Qdrant, {len(stored)} in turbopuffer")
    print(f"Text and metadata that differ: {wrong_fields} of {len(sent)}")
    print(f"Vectors that differ: {wrong_vectors} of {len(sample)} sampled")
    return in_qdrant == len(stored) and not wrong_fields and not wrong_vectors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("collection")
    raise SystemExit(0 if asyncio.run(copy(parser.parse_args().collection)) else 1)
