"""Ingestion pipeline: parse → chunk → embed → store."""

from __future__ import annotations

import logging

from rag_engine.config import settings
from rag_engine.ingestion.cache import load_cached_texts, save_cached_texts
from rag_engine.ingestion.chunker import create_chunks
from rag_engine.ingestion.embedder import Embedder, strip_markdown_for_embedding
from rag_engine.ingestion.parser import generate_document_id, parse_pdf
from rag_engine.store import VectorStore

logger = logging.getLogger(__name__)


async def ingest_pdf(
    store: VectorStore,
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
    await store.ensure_collection(collection, embedder.dense_dim)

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

    # Drop any chunks from a previous ingestion of this document. Chunk IDs
    # are content-derived, so an edited PDF would otherwise leave orphaned
    # chunks behind, and neighbour expansion would stitch stale and fresh
    # sequence indexes together. Done after parsing/chunking succeed so a
    # failed parse never wipes existing data.
    await store.delete_document(collection, document_id)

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
        dense_vectors = embedder.embed_texts(batch_texts)
        await store.upsert(collection, batch, batch_texts, dense_vectors)
        total_upserted += len(batch)
        logger.info("Stored %d / %d chunks", total_upserted, len(chunks))

    return document_id, len(chunks)
