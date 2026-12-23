# Enterprise RAG Engine

A retrieval-augmented generation (RAG) engine for querying financial documents (e.g. SEC filings, annual reports). Ingest PDFs, then ask questions and get sourced answers powered by Claude.

## Architecture

```
PDF ─→ Parse (pymupdf4llm) ─→ Chunk (table-aware, parent/child) ─→ Embed ─→ turbopuffer
                                                                                 │
Question ─→ Query Expansion + Filing Selection ─→ Hybrid Search (RRF) ─→ Rerank ─→ Claude ─→ Answer
```

**Key components:**

| Component | Description |
|---|---|
| **Ingestion** | PDF → markdown parsing, table-aware parent/child chunking, embeddings (Voyage, or a local model) |
| **Retrieval** | Vector + keyword (BM25) search in turbopuffer with Reciprocal Rank Fusion, filing selection by Claude, reranking (Voyage, or a local cross-encoder), neighbouring-chunk expansion |
| **Generation** | Claude-powered answer generation with source citations, streaming support |
| **Evaluation** | Evidence recall (text, source document, page), answer correctness, faithfulness, relevancy, precision and recall; Claude as judge, run on a Claude subscription via Claude Code |

## Prerequisites

- **Python 3.12+**
- **turbopuffer API key** (for the vector database; a paid cloud service)
- **Anthropic API key** (for answer generation)
- **Voyage AI API key** (for embeddings and reranking; not needed with local models)
- [uv](https://docs.astral.sh/uv/) (recommended package manager)

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/bigfacecatxue/enterprise-rag-engine.git
cd enterprise-rag-engine
```

### 2. Install dependencies

```bash
cd backend
uv sync --extra all
```

This installs all optional dependencies (ingestion, retrieval, LLM, eval). To install only what you need:

```bash
uv sync --extra ingestion --extra retrieval --extra llm
```

### 3. Configure environment

Create a `.env` file in the `backend/` directory:

```bash
ANTHROPIC_API_KEY=sk-ant-...
VOYAGE_API_KEY=pa-...
TURBOPUFFER_API_KEY=tpuf_...
```

The text of your documents is stored in turbopuffer's cloud, in Montreal unless you set `TURBOPUFFER_REGION`.

With the default models, the text of your documents and questions is also sent to Voyage AI. To send nothing to Voyage, set `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` (it runs on your machine) and `RERANK_ENABLED=false` instead of a Voyage key.

A collection only works with the embedding model it was built with. After changing `EMBEDDING_MODEL`, ingest into a new collection.

### 4. Ingest documents

Place your PDF files anywhere accessible, then run:

```bash
# Ingest a single PDF
.venv/bin/python -m rag_engine ingest ./report.pdf --company "Company Name"

# Ingest multiple PDFs
.venv/bin/python -m rag_engine ingest ./doc1.pdf ./doc2.pdf --company "Company Name"

# Force re-parse (ignore cache)
.venv/bin/python -m rag_engine ingest ./report.pdf --company "Company Name" --force-reparse
```

### 5. Ask questions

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
| `--collection` | Use a specific collection (default: `documents`) |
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

Queries can be limited with `company_name`, `filing_type` (e.g. `"10-K"`), `fiscal_year` (the year the reporting period ends in), and `period_end_from` / `period_end_to` (dates such as `"2023-01-31"`, inclusive). Type, year and period end date are read from each filing's first pages; documents ingested before a field was added don't have it, so its filter skips them. To add it, ingest the document again.

Companies number fiscal years differently (Ulta calls the year ended January 28, 2023 "fiscal 2022"), so the period end date is the safer filter.

**Filing selection.** When a query names a company and sets no other filter, Claude Haiku reads the question and that company's filing list (type and period end date) and picks the filings to search. 60% of the sources come from the picked filings and the rest from all of them, so a wrong pick can't hide the answer. On FinanceBench, evidence from the right filing reached the top 5 for 136 of 150 questions, up from 130 (measured on Qdrant; 135 on turbopuffer). It adds one small Claude call per query, made at the same time as query expansion. Set `FILING_SELECTION_ENABLED=false` to turn it off.

## Configuration

All settings can be overridden via environment variables or a `.env` file in `backend/`:

| Variable | Default | Description |
|---|---|---|
| `TURBOPUFFER_API_KEY` | (required) | turbopuffer API key |
| `TURBOPUFFER_REGION` | `aws-ca-central-1` | turbopuffer region (Montreal) |
| `ANTHROPIC_API_KEY` | (required) | Anthropic API key for Claude |
| `VOYAGE_API_KEY` | (required for `voyage-*`, `rerank-*`) | Voyage AI API key |
| `EMBEDDING_MODEL` | `voyage-4-large` | Dense embedding model |
| `LLM_MODEL` | `claude-sonnet-4-6` | Model for answer generation |
| `COLLECTION_NAME` | `documents` | Default collection |
| `CHUNK_SIZE` | `2000` | Child chunk size (characters) |
| `PARENT_CHUNK_SIZE` | `8000` | Parent chunk size (characters) |
| `RETRIEVAL_TOP_K` | `50` | Candidates from hybrid search |
| `RERANK_ENABLED` | `true` | Rerank candidates with `RERANK_MODEL` |
| `RERANK_MODEL` | `rerank-3` | Voyage reranker, or a local cross-encoder |
| `RERANK_TOP_N` | `5` | Sources sent to Claude, with or without reranking |
| `FILING_SELECTION_ENABLED` | `true` | Let Claude pick the filings to search when a company is given |
| `FILING_SELECTION_MODEL` | `claude-haiku-5-5` | Model that picks the filings |
| `FILING_SELECTION_SHARE` | `0.6` | Share of sources taken from the picked filings |

## Evaluation

Results on [FinanceBench](https://github.com/patronus-ai/financebench) (150 questions about SEC filings, December 2026):

| Measure | Result |
|---|---|
| Correct answers (Claude as judge) | 128/150 (85%) |
| Any evidence page in the top 10 | 143/150 (95%) |
| Any evidence page in the top 5 (what Claude gets) | 135/150 (90%) |
| Every evidence page in the top 5 | 128/150 (85%) |

Of the 22 wrong answers, 6 were missing data that retrieval didn't find. Most of the others come from differing ratio definitions, disputed reference answers or scoring. See the [failure analysis](backend/eval/FAILURE_ANALYSIS.md).

**Known limitation:** questions that need two financial statements (for example, cash flow divided by current liabilities) can fail when the search finds only one of them.

**Recommended enhancement:** a query router that detects these questions and searches for each statement separately. It isn't built yet because only 3 failures had this cause, too few to tune or test a router; it needs more multi-table questions first.

## Running Tests

```bash
cd backend
.venv/bin/python -m pytest tests/ -v
```

## Project Structure

```
enterprise-rag-engine/
├── backend/
│   ├── pyproject.toml
│   ├── src/rag_engine/
│   │   ├── cli.py              # CLI (ingest + query commands)
│   │   ├── config.py           # Settings (pydantic-settings)
│   │   ├── main.py             # FastAPI app
│   │   ├── store.py            # Vector store (turbopuffer)
│   │   ├── api/routes/         # HTTP endpoints
│   │   ├── ingestion/          # PDF parsing, chunking, embedding
│   │   ├── retrieval/          # Search, reranking, query expansion
│   │   ├── llm/                # Claude answer generation
│   │   ├── models/             # Pydantic schemas
│   │   ├── eval/               # Evaluation framework
│   │   └── utils/              # Table linearization utilities
│   ├── eval/                   # Evaluation analyses
│   └── tests/
└── scripts/                    # Utility scripts
```
