"""CLI for ingesting PDFs and querying the RAG engine interactively."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

from rag_engine.config import settings


async def _create_qdrant_client():  # noqa: ANN202
    """Create an AsyncQdrantClient with a health-check."""
    from qdrant_client import AsyncQdrantClient

    client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    try:
        await client.get_collections()
    except Exception:
        print(
            f"ERROR: Cannot connect to Qdrant at {settings.qdrant_host}:{settings.qdrant_port}\n"
            "Make sure Qdrant is running. You can start it with:\n"
            "  docker run -p 6333:6333 qdrant/qdrant",
            file=sys.stderr,
        )
        sys.exit(1)
    return client


async def cmd_ingest(args: argparse.Namespace) -> None:
    """Ingest one or more PDF files into Qdrant."""
    from rag_engine.ingestion.embedder import Embedder
    from rag_engine.ingestion.pipeline import ingest_pdf

    # Validate files
    paths: list[Path] = []
    for f in args.files:
        p = Path(f)
        if not p.exists():
            print(f"ERROR: File not found: {p}", file=sys.stderr)
            sys.exit(1)
        if p.suffix.lower() != ".pdf":
            print(f"WARNING: Skipping non-PDF file: {p}", file=sys.stderr)
            continue
        paths.append(p)

    if not paths:
        print("ERROR: No PDF files to ingest.", file=sys.stderr)
        sys.exit(1)

    client = await _create_qdrant_client()
    embedder = Embedder()

    # Optional Anthropic client for contextual embeddings
    anthropic_client = None
    if settings.contextual_embedding_enabled and settings.anthropic_api_key:
        try:
            from anthropic import Anthropic

            anthropic_client = Anthropic(api_key=settings.anthropic_api_key)
            print(f"Contextual embeddings enabled (model={settings.contextual_model})")
        except ImportError:
            print("WARNING: anthropic package not installed, skipping contextual embeddings")

    total_chunks = 0
    failed: list[str] = []
    start = time.time()

    for i, pdf_path in enumerate(paths):
        print(f"[{i + 1}/{len(paths)}] Ingesting {pdf_path.name}...", end=" ", flush=True)
        try:
            doc_id, n_chunks = await ingest_pdf(
                client=client,
                file_path=str(pdf_path),
                company_name=args.company,
                collection_name=args.collection,
                embedder=embedder,
                force_reparse=args.force_reparse,
                anthropic_client=anthropic_client,
            )
            total_chunks += n_chunks
            print(f"{n_chunks} chunks created (doc_id={doc_id[:12]})")
        except Exception as exc:
            print(f"FAILED: {exc}", file=sys.stderr)
            failed.append(pdf_path.name)

    await client.close()
    elapsed = time.time() - start

    print(f"\nDone in {elapsed:.1f}s — {total_chunks} chunks from {len(paths) - len(failed)} files")
    if failed:
        print(f"Failed: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)


async def cmd_query(args: argparse.Namespace) -> None:
    """Interactive Q&A loop."""
    from rag_engine.ingestion.embedder import Embedder
    from rag_engine.llm.generator import AnswerGenerator
    from rag_engine.models.schemas import (
        SSEAnswerChunkEvent,
        SSEErrorEvent,
        SSESourcesEvent,
    )
    from rag_engine.retrieval.engine import retrieve, retrieve_stream
    from rag_engine.retrieval.expander import QueryExpander
    from rag_engine.retrieval.reranker import Reranker

    client = await _create_qdrant_client()

    # Pre-load models once
    embedder = Embedder()
    reranker = Reranker() if settings.rerank_enabled else None
    generator = AnswerGenerator()
    expander = QueryExpander()

    collection = args.collection or settings.collection_name
    print("RAG Engine Interactive Q&A")
    print(f"Collection: {collection}")
    if args.company:
        print(f"Company filter: {args.company}")
    print('Type your question (or "quit" to exit)\n')

    try:
        while True:
            try:
                query = input("Question: ").strip()
            except EOFError:
                break

            if not query or query.lower() in ("quit", "exit", "q"):
                break

            if args.no_stream:
                response = await retrieve(
                    client=client,
                    query=query,
                    collection_name=args.collection,
                    company_name=args.company,
                    embedder=embedder,
                    reranker=reranker,
                    generator=generator,
                    expander=expander,
                )
                print(f"\n{response.answer}\n")
                if not args.no_sources:
                    _print_sources(response.sources)
            else:
                print("\nAnswer: ", end="", flush=True)
                sources = []
                async for event in retrieve_stream(
                    client=client,
                    query=query,
                    collection_name=args.collection,
                    company_name=args.company,
                    embedder=embedder,
                    reranker=reranker,
                    generator=generator,
                    expander=expander,
                ):
                    if isinstance(event, SSEAnswerChunkEvent):
                        print(event.text, end="", flush=True)
                    elif isinstance(event, SSESourcesEvent):
                        sources = event.sources
                    elif isinstance(event, SSEErrorEvent):
                        print(f"\nError: {event.message}", file=sys.stderr)
                print("\n")
                if not args.no_sources and sources:
                    _print_sources(sources)
    except KeyboardInterrupt:
        pass

    print("Goodbye!")
    await client.close()


def _print_sources(sources: list) -> None:
    """Print source citations with retrieved text."""
    if not sources:
        return
    print("Sources:")
    for i, src in enumerate(sources, 1):
        meta = src.metadata
        label = meta.source_file
        if meta.company_name:
            label += f" ({meta.company_name})"
        print(f"  [{i}] {label}, p.{meta.page_label}")
    print()


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="rag-engine",
        description="Enterprise RAG Engine — ingest PDFs and ask questions",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- ingest ---
    ingest_p = subparsers.add_parser("ingest", help="Ingest PDF files into the vector store")
    ingest_p.add_argument("files", nargs="+", help="PDF file paths to ingest")
    ingest_p.add_argument("--company", default="", help="Company name for metadata filtering")
    ingest_p.add_argument("--collection", default="", help="Qdrant collection name")
    ingest_p.add_argument(
        "--force-reparse", action="store_true", help="Ignore parse cache, re-parse PDFs"
    )

    # --- query ---
    query_p = subparsers.add_parser("query", help="Interactive Q&A over ingested documents")
    query_p.add_argument("--collection", default="", help="Qdrant collection name")
    query_p.add_argument("--company", default="", help="Filter results by company name")
    query_p.add_argument("--no-sources", action="store_true", help="Hide source citations")
    query_p.add_argument("--no-stream", action="store_true", help="Wait for full answer instead of streaming")

    args = parser.parse_args()
    if args.command == "ingest":
        asyncio.run(cmd_ingest(args))
    elif args.command == "query":
        asyncio.run(cmd_query(args))


if __name__ == "__main__":
    main()
