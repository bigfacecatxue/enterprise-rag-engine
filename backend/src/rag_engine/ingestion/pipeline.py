"""Ingestion pipeline: parse → chunk → embed → upsert to Qdrant."""

from __future__ import annotations

import logging

from qdrant_client import AsyncQdrantClient, models

from rag_engine.config import settings
from rag_engine.ingestion.cache import load_cached_texts, save_cached_texts
from rag_engine.ingestion.chunker import create_chunks
from rag_engine.ingestion.embedder import Embedder, strip_markdown_for_embedding
from rag_engine.ingestion.parser import generate_document_id, parse_pdf
from rag_engine.models.schemas import Chunk

logger = logging.getLogger(__name__)

DENSE_DIM = 384  # BAAI/bge-small-en-v1.5


async def ensure_collection(
    client: AsyncQdrantClient,
    collection_name: str,
) -> None:
    """Create the Qdrant collection if it doesn't exist.

    Uses named vectors: 'dense' (384-dim) + 'sparse' (BM25).
    """
    collections = await client.get_collections()
    existing = [c.name for c in collections.collections]
    if collection_name in existing:
        return

    await client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=DENSE_DIM,
                distance=models.Distance.COSINE,
            ),
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            ),
        },
    )


async def ingest_pdf(
    client: AsyncQdrantClient,
    file_path: str,
    company_name: str = "",
    collection_name: str = "",
    embedder: Embedder | None = None,
    force_reparse: bool = False,
    anthropic_client: object | None = None,
) -> tuple[str, int]:
    """Orchestrate PDF ingestion: parse → chunk → embed → upsert.

    Returns (document_id, chunks_created).
    """
    collection = collection_name or settings.collection_name
    await ensure_collection(client, collection)

    # Generate ID first (needed as cache key)
    document_id = generate_document_id(file_path, company_name)

    # Parse (with optional cache)
    use_cache = settings.parse_cache_enabled and not force_reparse
    texts = None
    if use_cache:
        texts = load_cached_texts(settings.parse_cache_dir, document_id)

    if texts is None:
        logger.info("Parsing PDF: %s", file_path)
        texts = parse_pdf(file_path)
        if use_cache:
            save_cached_texts(settings.parse_cache_dir, document_id, texts, file_path)

    logger.info("Parsed %d text elements", len(texts))

    # Chunk
    chunks = create_chunks(
        texts=texts,
        document_id=document_id,
        source_file=file_path,
        company_name=company_name,
        parent_chunk_size=settings.parent_chunk_size,
        child_chunk_size=settings.chunk_size,
        child_chunk_overlap=settings.chunk_overlap,
    )

    logger.info("Created %d chunks", len(chunks))

    if not chunks:
        return document_id, 0

    # Contextualize child chunks with document-level context
    if settings.contextual_embedding_enabled:
        from rag_engine.ingestion.contextualizer import contextualize_chunks

        full_text = "\n\n".join(texts)
        chunks = contextualize_chunks(
            chunks, full_text, client=anthropic_client,
        )

    # Partition: only children get embedded; parents are upserted payload-only.
    children = [c for c in chunks if c.metadata.chunk_type == "child"]
    parents = [c for c in chunks if c.metadata.chunk_type == "parent"]

    # Embed and upsert children in batches to avoid OOM on large documents.
    if embedder is None:
        embedder = Embedder()

    batch_size = settings.ingestion_batch_size
    total_upserted = 0
    for start in range(0, len(children), batch_size):
        batch = children[start : start + batch_size]
        batch_texts = [strip_markdown_for_embedding(c.text) for c in batch]
        logger.info(
            "Embedding batch %d-%d of %d children...",
            start, start + len(batch), len(children),
        )
        dense_embeddings = embedder.embed_texts(batch_texts)
        sparse_embeddings = embedder.embed_sparse(batch_texts)

        points = _build_child_points(batch, dense_embeddings, sparse_embeddings)
        await client.upsert(collection_name=collection, points=points)
        total_upserted += len(points)
        logger.info("Upserted %d / %d children", total_upserted, len(children))

    # Upsert parents payload-only (no vectors — never queried by vector search).
    if parents:
        parent_points = _build_parent_points(parents)
        await client.upsert(collection_name=collection, points=parent_points)
        logger.info("Upserted %d parent points (payload-only)", len(parent_points))

    return document_id, len(chunks)


def _chunk_payload(chunk: Chunk) -> dict:
    """Serialize chunk metadata + text into the Qdrant payload."""
    return {
        "text": chunk.text,
        "document_id": chunk.metadata.document_id,
        "source_file": chunk.metadata.source_file,
        "company_name": chunk.metadata.company_name,
        "page_number": chunk.metadata.page_number,
        "chunk_type": chunk.metadata.chunk_type,
        "parent_id": chunk.metadata.parent_id,
        "content_type": chunk.metadata.content_type,
        "child_ids": chunk.metadata.child_ids,
        "start_index": chunk.metadata.start_index,
    }


def _build_child_points(
    chunks: list[Chunk],
    dense_embeddings: list[list[float]],
    sparse_embeddings: list[dict],
) -> list[models.PointStruct]:
    """Build Qdrant point structs for child chunks (with dense + sparse vectors)."""
    points = []
    for chunk, dense_vec, sparse_vec in zip(
        chunks, dense_embeddings, sparse_embeddings, strict=True
    ):
        points.append(models.PointStruct(
            id=chunk.id,
            vector={
                "dense": dense_vec,
                "sparse": models.SparseVector(
                    indices=sparse_vec["indices"],
                    values=sparse_vec["values"],
                ),
            },
            payload=_chunk_payload(chunk),
        ))
    return points


def _build_parent_points(chunks: list[Chunk]) -> list[models.PointStruct]:
    """Build payload-only Qdrant points for parent chunks (no vectors).

    Qdrant accepts points that omit all named vectors; parents are never
    queried by similarity, only fetched by ID via expand_to_parents.
    """
    return [
        models.PointStruct(
            id=chunk.id,
            vector={},
            payload=_chunk_payload(chunk),
        )
        for chunk in chunks
    ]
