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


async def ensure_collection(
    client: AsyncQdrantClient,
    collection_name: str,
    dense_dim: int,
) -> None:
    """Create the Qdrant collection if it doesn't exist.

    Uses named vectors: 'dense' (`dense_dim`) + 'sparse' (BM25). Adds payload
    indexes for neighbour expansion and for the date filter.

    Raises ValueError if the collection was built for another vector size, before
    `ingest_pdf` deletes anything from it.
    """
    collections = await client.get_collections()
    existing = [c.name for c in collections.collections]
    if collection_name in existing:
        info = await client.get_collection(collection_name)
        size = info.config.params.vectors["dense"].size
        if size != dense_dim:
            raise ValueError(
                f"Collection '{collection_name}' holds {size}-dimension vectors, but "
                f"{settings.embedding_model} makes {dense_dim}. Ingest into a new "
                "collection, or set EMBEDDING_MODEL to the model it was built with."
            )
        await ensure_indexes(client, collection_name)
        return

    await client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=dense_dim,
                distance=models.Distance.COSINE,
            ),
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            ),
        },
    )

    await ensure_indexes(client, collection_name)


async def ensure_indexes(client: AsyncQdrantClient, collection_name: str) -> None:
    """Index the payload fields that filters use. Safe to repeat."""
    # document_id and sequence_index: neighbour expansion and the filing list.
    # period_end: the date filter (Qdrant compares dates only with an index).
    fields = {
        "document_id": models.PayloadSchemaType.KEYWORD,
        "sequence_index": models.PayloadSchemaType.INTEGER,
        "period_end": models.PayloadSchemaType.DATETIME,
    }
    for name, schema in fields.items():
        await client.create_payload_index(
            collection_name=collection_name, field_name=name, field_schema=schema
        )


async def delete_document(
    client: AsyncQdrantClient,
    collection_name: str,
    document_id: str,
) -> None:
    """Delete every point belonging to `document_id` from the collection."""
    await client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            )
        ),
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
    if embedder is None:
        embedder = Embedder()
    await ensure_collection(client, collection, embedder.dense_dim)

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

    # Drop any points from a previous ingestion of this document. Chunk IDs
    # are content-derived, so an edited PDF would otherwise leave orphaned
    # chunks behind, and neighbour expansion would stitch stale and fresh
    # sequence indexes together. Done after parsing/chunking succeed so a
    # failed parse never wipes existing data.
    await delete_document(client, collection, document_id)

    if not chunks:
        return document_id, 0

    # Contextualize child chunks with document-level context
    if settings.contextual_embedding_enabled:
        from rag_engine.ingestion.contextualizer import contextualize_chunks

        full_text = "\n\n".join(texts)
        chunks = contextualize_chunks(
            chunks, full_text, client=anthropic_client,
        )

    # Embed and upsert in batches to avoid OOM on large documents. With
    # pseudo-parents there are no parent chunks — all chunks are children.
    batch_size = settings.ingestion_batch_size
    total_upserted = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_texts = [strip_markdown_for_embedding(c.text) for c in batch]
        logger.info(
            "Embedding batch %d-%d of %d...",
            start, start + len(batch), len(chunks),
        )
        dense_embeddings = embedder.embed_texts(batch_texts)
        sparse_embeddings = embedder.embed_sparse(batch_texts)

        points = _build_points(batch, dense_embeddings, sparse_embeddings)
        await client.upsert(collection_name=collection, points=points)
        total_upserted += len(points)
        logger.info("Upserted %d / %d points", total_upserted, len(chunks))

    return document_id, len(chunks)


def _chunk_payload(chunk: Chunk) -> dict:
    """Serialize chunk metadata + text into the Qdrant payload."""
    return {
        "text": chunk.text,
        "document_id": chunk.metadata.document_id,
        "source_file": chunk.metadata.source_file,
        "company_name": chunk.metadata.company_name,
        "filing_type": chunk.metadata.filing_type,
        "fiscal_year": chunk.metadata.fiscal_year,
        "period_end": (
            chunk.metadata.period_end.isoformat() if chunk.metadata.period_end else None
        ),
        "page_number": chunk.metadata.page_number,
        "chunk_type": chunk.metadata.chunk_type,
        "parent_id": chunk.metadata.parent_id,
        "content_type": chunk.metadata.content_type,
        "sequence_index": chunk.metadata.sequence_index,
    }


def _build_points(
    chunks: list[Chunk],
    dense_embeddings: list[list[float]],
    sparse_embeddings: list[dict],
) -> list[models.PointStruct]:
    """Build Qdrant point structs from chunks and embeddings."""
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
