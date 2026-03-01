# Enterprise RAG Engine — Project Plan

## Project Overview
A production-grade Retrieval-Augmented Generation (RAG) system for querying complex financial documents with citations, hybrid search, and automated evaluation.

**Target Roles:** Applied AI Engineer, Data Engineer, Search Engineer

---

## Tech Stack

| Component | Choice |
|---|---|
| Vector DB | Qdrant (Docker, local) |
| Embeddings | FastEmbed (local, no API needed) |
| Document Parsing | Unstructured.io (open-source) |
| Re-ranker | Cohere Re-rank (free tier) |
| Orchestration | LangChain |
| LLM | Claude API (`claude-opus-4-6`) |
| Evaluation LLM | Claude API (`claude-sonnet-4-6`) |
| Backend | FastAPI (Python) |
| Main Chat UI | Next.js |
| Eval Dashboard | Streamlit + RAGAS |
| Containerization | Docker Compose |

---

## Dataset

### Demo Corpus
- **Source:** SEC EDGAR 10-K/10-Q filings for the ~98 companies covered by FinanceBench, pre-ingested into Qdrant
- **UI:** Company selector dropdown — users pick any company from the corpus and ask free-form questions
- **Ingestion benchmark:** OmniDocBench (validates parsing quality)
- **Stretch goal:** Expand corpus to S&P 500 most recent 10-Ks for a broader demo

### RAG Benchmark
- **Source:** Full FinanceBench dataset (`Pacifico/financebench-rag` on HuggingFace)
- **Size:** ~150 expert-curated Q&A pairs with verified answers and source citations
- **Used for:** RAGAS evaluation only (Faithfulness, Answer Relevancy, Context Precision, Context Recall)

### Why the same documents serve both purposes
FinanceBench's source documents are SEC filings — the same files ingested for the demo corpus. Ingesting the ~98 FinanceBench companies therefore populates the demo corpus *and* makes RAGAS eval meaningful (questions run against the actual indexed documents).

**Note on eval integrity:** Chunking strategy, embedding model, and retrieval parameters are fixed *before* running RAGAS — not iterated to overfit benchmark scores. RAG pipelines have no training loop; indexing raw documents never exposes the Q&A pairs to the system.

---

## Evaluation Strategy

### Layer 1: Ingestion Quality
- Validate PDF parsing (tables, layout, text extraction) using OmniDocBench
- Metrics: Table Accuracy, Layout Score, Parse Success Rate

### Layer 2: RAG Pipeline Quality (Streamlit Dashboard)
- RAGAS metrics across full FinanceBench test set (~150 questions):
  - Faithfulness
  - Answer Relevancy
  - Context Precision
  - Context Recall

---

## Architecture Components (To Be Built)

1. **Multimodal Ingestion Pipeline**
   - Unstructured.io for PDF processing
   - Table extraction → Markdown/JSON format
   - Parent-Child chunking strategy
   - Must handle full FinanceBench document set (~98 companies, multiple filings each)

2. **Hybrid Retrieval Engine**
   - Qdrant with Hybrid Search (BM25 sparse + dense vectors)
   - Cohere Re-rank (top 50 → re-rank → top 5 to LLM)
   - Company metadata field on every chunk — enables per-company filtering

3. **Provenance & Citation Layer**
   - Metadata: page numbers + document IDs stored in Qdrant
   - Frontend: clickable citations showing original PDF page

4. **Chat UI**
   - Company selector dropdown (filters Qdrant by `company` metadata)
   - Free-form question input after company is selected

5. **Evaluation Dashboard**
   - Streamlit app
   - Displays RAGAS metrics across full FinanceBench test set
   - OmniDocBench ingestion quality scores

---

## Deployment
- Fully local via Docker Compose
- One `docker-compose up` spins up: Qdrant + Backend + Frontend
- Cloud migration is a config change (not an architecture change)

---

## Next Steps (Pick up here next session)
- [ ] **Prepare RAGAS test set** — download full FinanceBench from HuggingFace (`Pacifico/financebench-rag`); ingest the source SEC filing documents into Qdrant (this also populates the demo corpus); store Q&A pairs as `eval/test_set.json`
- [ ] Design folder/project structure
- [ ] Set up Python environment and dependencies
- [ ] Scaffold FastAPI backend
- [ ] Build ingestion pipeline
- [ ] Set up Qdrant + hybrid search
- [ ] Build Next.js chat UI
- [ ] Build Streamlit evaluation dashboard
- [ ] Docker Compose setup
