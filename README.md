# Enterprise RAG Engine

A retrieval-augmented generation (RAG) engine for querying financial documents (e.g. SEC filings, annual reports). Ingest PDFs, then ask questions and get sourced answers powered by Claude.

## Architecture

```
PDF ─→ Parse (pymupdf4llm) ─→ Chunk (table-aware, parent/child) ─→ Embed (dense + sparse) ─→ Qdrant
                                                                                                │
Question ─→ Query Expansion ─→ Hybrid Search (RRF) ─→ Rerank ─→ Claude ─→ Answer
```

**Key components:**

| Component | Description |
|---|---|
| **Ingestion** | PDF → markdown parsing, table-aware parent/child chunking, dense (Voyage, or a local model) + sparse (BM25) embeddings |
| **Retrieval** | Hybrid search with Reciprocal Rank Fusion, reranking (Voyage, or a local cross-encoder), neighbouring-chunk expansion |
| **Generation** | Claude-powered answer generation with source citations, streaming support |
| **Evaluation** | Evidence recall (text, source document, page), answer correctness, faithfulness, relevancy, precision and recall; Claude as judge, run on a Claude subscription via Claude Code |

## Prerequisites

- **Python 3.12+**
- **Docker** (for Qdrant vector database)
- **Anthropic API key** (for answer generation)
- **Voyage AI API key** (for embeddings and reranking; not needed with local models)
- [uv](https://docs.astral.sh/uv/) (recommended package manager)

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/bigfacecatxue/enterprise-rag-engine.git
cd enterprise-rag-engine
```

### 2. Start Qdrant

```bash
docker compose up qdrant -d
```

This starts Qdrant on `localhost:6333`.

### 3. Install dependencies

```bash
cd backend
uv sync --extra all
```

This installs all optional dependencies (ingestion, retrieval, LLM, eval). To install only what you need:

```bash
uv sync --extra ingestion --extra retrieval --extra llm
```

### 4. Configure environment

Create a `.env` file in the `backend/` directory:

```bash
ANTHROPIC_API_KEY=sk-ant-...
VOYAGE_API_KEY=pa-...
```

With the default models, the text of your documents and questions is sent to Voyage AI. To embed and search on your machine, set `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` and `RERANK_ENABLED=false` instead of a Voyage key.

A collection only works with the embedding model it was built with. After changing `EMBEDDING_MODEL`, ingest into a new collection.

### 5. Ingest documents

Place your PDF files anywhere accessible, then run:

```bash
# Ingest a single PDF
.venv/bin/python -m rag_engine ingest ./report.pdf --company "Company Name"

# Ingest multiple PDFs
.venv/bin/python -m rag_engine ingest ./doc1.pdf ./doc2.pdf --company "Company Name"

# Force re-parse (ignore cache)
.venv/bin/python -m rag_engine ingest ./report.pdf --company "Company Name" --force-reparse
```

### 6. Ask questions

```bash
.venv/bin/python -m rag_engine query --company "Company Name"
```

This starts an interactive session with streaming answers:

```
RAG Engine Interactive Q&A
Collection: documents
Company filter: Company Name
Type your question (or "quit" to exit)

Question: What was the total revenue in 2024?

Answer: Based on the financial statements...

Sources:
  [1] annual-report-2024.pdf (Company Name), p.45
  [2] annual-report-2024.pdf (Company Name), p.12
```

**Options:**

| Flag | Description |
|---|---|
| `--company` | Filter results by company name |
| `--collection` | Use a specific Qdrant collection (default: `documents`) |
| `--no-stream` | Wait for full answer instead of streaming |
| `--no-sources` | Hide source citations |

## Running the API Server

You can also run the full FastAPI server:

```bash
.venv/bin/python -m uvicorn rag_engine.main:app --reload
```

**Endpoints:**

- `POST /ingest/` — Upload and ingest a PDF
- `POST /query/` — Query with JSON response
- `POST /query/stream` — Query with streaming SSE response
- `GET /health` — Health check

Queries can be limited with `company_name`, `filing_type` (e.g. `"10-K"`) and `fiscal_year` (the year the reporting period ends in). Type and year are read from each filing's first pages; documents ingested before this was added have neither, so these filters skip them.

## Configuration

All settings can be overridden via environment variables or a `.env` file in `backend/`:

| Variable | Default | Description |
|---|---|---|
| `QDRANT_HOST` | `localhost` | Qdrant server host |
| `QDRANT_PORT` | `6333` | Qdrant server port |
| `ANTHROPIC_API_KEY` | (required) | Anthropic API key for Claude |
| `VOYAGE_API_KEY` | (required for `voyage-*`, `rerank-*`) | Voyage AI API key |
| `EMBEDDING_MODEL` | `voyage-4-large` | Dense embedding model |
| `LLM_MODEL` | `claude-sonnet-4-6` | Model for answer generation |
| `COLLECTION_NAME` | `documents` | Default Qdrant collection |
| `CHUNK_SIZE` | `2000` | Child chunk size (characters) |
| `PARENT_CHUNK_SIZE` | `8000` | Parent chunk size (characters) |
| `RETRIEVAL_TOP_K` | `50` | Candidates from hybrid search |
| `RERANK_ENABLED` | `true` | Rerank candidates with `RERANK_MODEL` |
| `RERANK_MODEL` | `rerank-3` | Voyage reranker, or a local cross-encoder |
| `RERANK_TOP_N` | `5` | Sources sent to Claude, with or without reranking |

## Running Tests

```bash
cd backend
.venv/bin/python -m pytest tests/ -v
```

## Project Structure

```
enterprise-rag-engine/
├── docker-compose.yml          # Qdrant service
├── backend/
│   ├── pyproject.toml
│   ├── src/rag_engine/
│   │   ├── cli.py              # CLI (ingest + query commands)
│   │   ├── config.py           # Settings (pydantic-settings)
│   │   ├── main.py             # FastAPI app
│   │   ├── api/routes/         # HTTP endpoints
│   │   ├── ingestion/          # PDF parsing, chunking, embedding
│   │   ├── retrieval/          # Search, reranking, query expansion
│   │   ├── llm/                # Claude answer generation
│   │   ├── models/             # Pydantic schemas
│   │   ├── eval/               # Evaluation framework
│   │   └── utils/              # Table linearization utilities
│   └── tests/
└── scripts/                    # Utility scripts
```
