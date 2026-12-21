"""Bulk-ingest FinanceBench PDFs for evaluation."""

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path

from rag_engine.config import settings
from rag_engine.ingestion.embedder import Embedder
from rag_engine.ingestion.parser import generate_document_id
from rag_engine.ingestion.pipeline import ingest_pdf
from rag_engine.store import create_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk ingest FinanceBench PDFs")
    parser.add_argument("--clean", action="store_true", help="Delete collection first")
    parser.add_argument("--force-reparse", action="store_true", help="Ignore parse cache, re-parse all PDFs")
    args = parser.parse_args()

    data_dir = Path(settings.eval_data_path)
    dataset_path = data_dir / "financebench.json"
    pdf_dir = data_dir / "pdfs"

    items = json.loads(dataset_path.read_text())

    # Get unique PDFs
    seen: set[str] = set()
    pdfs: list[tuple[str, str]] = []  # (filename, company)
    for item in items:
        doc = item["source_doc"]
        if doc not in seen:
            seen.add(doc)
            pdfs.append((doc, item.get("company", "")))

    logger.info("Found %d unique PDFs to ingest", len(pdfs))

    store = create_store()
    # Share one embedder across all documents to avoid reloading models
    embedder = Embedder()

    if args.clean:
        await store.delete_collection(settings.collection_name)
        logger.info("Deleted collection '%s'", settings.collection_name)
    await store.ensure_collection(settings.collection_name, embedder.dense_dim)

    ingested_ids = {
        filing.document_id
        for company in {company for _, company in pdfs}
        for filing in await store.list_filings(settings.collection_name, company)
    }
    if ingested_ids:
        logger.info("Found %d documents already ingested, will skip them", len(ingested_ids))

    # Filter out already-ingested PDFs
    remaining: list[tuple[str, str]] = []
    for doc_name, company in pdfs:
        doc_id = generate_document_id(str(pdf_dir / doc_name), company)
        if doc_id not in ingested_ids:
            remaining.append((doc_name, company))

    logger.info("%d PDFs remaining to ingest (skipping %d already done)", len(remaining), len(pdfs) - len(remaining))

    # Create Anthropic client for contextual embeddings (reused across documents)
    anthropic_client = None
    if settings.contextual_embedding_enabled and settings.anthropic_api_key:
        try:
            from anthropic import Anthropic

            anthropic_client = Anthropic(api_key=settings.anthropic_api_key)
            logger.info("Contextual embeddings enabled (model=%s)", settings.contextual_model)
        except ImportError:
            logger.warning("anthropic package not installed, skipping contextual embeddings")

    total_chunks = 0
    failed: list[str] = []
    start_time = time.time()

    for i, (doc_name, company) in enumerate(remaining):
        pdf_path = pdf_dir / doc_name
        if not pdf_path.exists():
            logger.warning("PDF not found: %s", pdf_path)
            failed.append(doc_name)
            continue

        try:
            doc_id, n_chunks = await ingest_pdf(
                store=store,
                file_path=str(pdf_path),
                company_name=company,
                embedder=embedder,
                force_reparse=args.force_reparse,
                anthropic_client=anthropic_client,
            )
            total_chunks += n_chunks
            logger.info(
                "[%d/%d] %s: %d chunks (doc_id=%s)",
                i + 1, len(remaining), doc_name, n_chunks, doc_id,
            )
        except Exception:
            logger.exception("Failed to ingest %s", doc_name)
            failed.append(doc_name)

    elapsed = time.time() - start_time
    await store.close()

    logger.info("=== Bulk Ingestion Complete ===")
    logger.info("  New documents: %d/%d", len(remaining) - len(failed), len(remaining))
    logger.info("  Previously ingested: %d", len(pdfs) - len(remaining))
    logger.info("  Total new chunks: %d", total_chunks)
    logger.info("  Failed: %d %s", len(failed), failed if failed else "")
    logger.info("  Time: %.1fs", elapsed)


if __name__ == "__main__":
    asyncio.run(main())
