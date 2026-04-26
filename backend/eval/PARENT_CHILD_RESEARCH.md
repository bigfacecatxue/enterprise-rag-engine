# Parent-Child Chunking Research & Sliding-Window Experiment

## Summary

Tested **sliding-window parent chunks (radius 1) + skip parent embedding** against the
existing fixed-bucket parent-child chunker. Both runs had query expansion **off** so
the delta is attributable to chunking only.

| Metric | Baseline (fixed-bucket) | Sliding window (radius 1) | Delta |
|---|---|---|---|
| pass@5  | 71.33 % | 67.33 % | **−4.00** |
| pass@10 | **82.00 %** | 76.67 % | **−5.33** |
| pass@20 | 90.00 % | 81.33 % | **−8.67** |

- Baseline run: `47a36e22f0a8` (2026-04-25) — 84 PDFs, 39,774 chunks, all embedded.
- Experiment run: `a62c6e74702b` (2026-04-26) — same corpus, 66,756 chunks (33,378 children + 33,378 payload-only parents), only children embedded.
- Question-level diff: **0 rescued, 8 regressed @10**, 115 pass-in-both, 27 fail-in-both. Full table at `eval/results/sliding_window_comparison_v2.md`.

**Verdict:** sliding-window with radius 1 + overlap merging *regresses* retrieval on this
dataset. The "skip parent embedding" half is a clear win (ingestion 22 % faster: 167 → 130 min,
~6.4k fewer embeddings). The chunking half is not.

## What we changed

Implementation lives in: `chunker.py`, `models/schemas.py`, `pipeline.py`, `retrieval/search.py`.

1. **Chunker (`create_chunks`)**: each child at index *n* gets a unique parent whose text =
   `"\n\n".join(children[max(0, n−1) : min(N, n+2)])` — i.e. self plus 1 neighbour on each
   side (radius 1 = 3 children per window). Parent metadata carries `child_ids` and
   `start_index`. Replaces the previous fixed-bucket grouping (~4–5 children per parent).
2. **Pipeline**: chunks partitioned into children (embedded + upserted) and parents
   (upserted with `vector={}`, payload-only). Qdrant accepts named-vector points that
   omit all named vectors — confirmed at scale (33k payload-only points).
3. **`expand_to_parents`**: looks up each child's parent, sorts windows by
   `(document_id, start_index)`, merges overlapping/adjacent windows *within the same
   document*, fetches the union of children, concatenates child text in window order,
   ranks merged blocks by best contributing child score.
4. **Schema**: `ChunkMetadata` gained `child_ids: list[str]` and `start_index: int`.

## Bug found during the experiment

First run scored worse than the published numbers above (pass@10 = 0.7400). Inspection of
question #1 (3M) showed top-5 blocks containing wildly mismatched text. Root cause: the
merge step sorted parents by `start_index` only and merged any windows whose ranges
overlapped — without checking they came from the same document. Each document numbers its
children starting at 0, so windows from different docs at the same start_index were
silently merged. Example: 3M has three PDFs in the corpus; child #5 in `3M_2018_10K` got
merged with child #5 in `3M_2022_10K`, yielding Frankenstein blocks that consumed top-k
slots while displacing the real evidence-bearing chunks.

Fix at `retrieval/search.py`: include `document_id` in the sort key and the merge
predicate. Regression test added at
`tests/test_search.py::test_expand_to_parents_does_not_merge_across_documents`.

The bug accounted for ~2.5 points across pass@5/10/20:

| Metric | Before fix | After fix | Δ from fix |
|---|---|---|---|
| pass@5  | 0.6600 | 0.6733 | +0.0133 |
| pass@10 | 0.7400 | 0.7667 | +0.0267 |
| pass@20 | 0.7867 | 0.8133 | +0.0267 |

The remainder of the gap to baseline is structural — not a bug.

## Why radius 1 lost (structural reasons)

Two effects combine; each is mechanical, not implementation-dependent.

**1. Smaller per-block context.** Baseline (`parent_chunk_size=8000`,
`child_chunk_size=2000`) has parents averaging 4–5 children = ~7,170 chars (top-5 mean).
Sliding window radius 1 has parents averaging 3 children = ~6,463 chars (top-5 mean). The
evaluator concatenates top-k blocks before checking evidence, so 25–40 % less context per
slot directly hurts when evidence text is long.

**2. Asymmetry across bucket boundaries.** Fixed-bucket grouping gives a child its full
bucket as context. When two reranked children straddle a bucket boundary (one at the end
of bucket A, one at the start of bucket B), the union is **two large blocks** covering
both halves of the document around the boundary. The sliding-window+merge equivalent
covers only `[n−1 .. n+2]` of the outermost retrieved children — strictly less. The
"sliding window fixes evidence-on-boundary" theory is real but rare on this corpus: 0
questions on FinanceBench fired that case in our run.

The merge step makes (1) worse: when several reranked children are adjacent in the doc,
their windows merge into one big block that consumes a single top-k slot, leaving fewer
distinct blocks to populate `chunks[:10]` and `chunks[:20]`. That's why pass@20 took the
biggest hit (−8.67) and pass@5 the smallest (−4.00).

## What the field actually uses

| Framework | Pattern | How parents are produced |
|---|---|---|
| LangChain | `ParentDocumentRetriever` | Pre-defined parent chunks; child stores `parent_id`; parents in a separate doc store. **Static** window. |
| LlamaIndex | `SentenceWindowNodeParser` | Each child = one sentence; metadata carries surrounding **5 sentences on each side** (radius 5); window swapped in via `MetadataReplacementPostProcessor`. **Dynamic.** |
| Vector-DB native ("pseudo parents") | Per-child `document_id` + `sequence_number`; query-time stitch of ±N neighbours. | **Dynamic, no parent objects.** |

Recurring numbers across Pinecone, Weaviate, LlamaIndex, Snowflake, Databricks docs:

- Child chunk: 256–512 tokens (or 100–500). LlamaIndex default 1024.
- Overlap: 10–20 % of chunk size.
- Parent: 500–2,000 tokens, or "the document section the child belongs to."
- Top-k: scale with chunk size (LlamaIndex: chunk 1024 → k=2; chunk 512 → k=4). Snowflake
  found top-50 > top-10 on FinanceBench-style queries.

### Findings specific to financial documents

1. **Structure-aware chunking beats fixed splits by 5–10 points** (Snowflake: ~500 queries
   over 23k 10-K/10-Q filings).
2. **Table linearization is the single biggest lever**: Steven B (Medium, "Building a
   Financial RAG System Pt 5/6") reports recall **52.6 % → 87.7 %** purely by converting
   raw HTML/markdown tables into linear `"Total net sales | 416,161 | 391,035 | 383,285"`
   form. We do this for embedding (`embedder.strip_markdown_for_embedding`) but **not for
   reranking** — see "Recommendations" below.
3. **Embedding model**: generic `bge-large` ≈ 0.52 Recall@10 on FinanceBench; finance-tuned
   `Fin-E5` ≈ 0.68 (+30 % relative). Fin-E5 base = `e5-mistral-7b-instruct`, **7 B params,
   ~14 GB FP16** — does not fit on this machine (no GPU, 7.6 GB RAM). Practical
   drop-in: `FinLang/finance-embeddings-investopedia` (110 M params, 768-dim,
   bge-base finetune). Reports 15–20 % recall lift on finance benchmarks.
4. **Anthropic Contextual Retrieval**: hybrid alone −49 % retrieval failures, +rerank
   −67 %. Already implemented in this repo, currently disabled (memory note: not worth
   the cost on this clean corpus).

## How this repo lines up

| Knob | Current | Field consensus | Verdict |
|---|---|---|---|
| Child size | 2,000 chars (~500 tok) | 256–512 tok | ✓ |
| Parent size (fixed bucket) | 8,000 chars (~2,000 tok) | 500–2,000 tok | ✓ |
| Overlap | 200 chars (~10 %) | 10–20 % | ✓ |
| Hybrid (dense + BM25) | yes | yes | ✓ |
| Cross-encoder rerank | `bge-reranker-v2-m3` | yes | ✓ |
| Table linearization (embedding) | yes | best practice | ✓ |
| Table linearization (reranker) | **no** (raw markdown to cross-encoder) | yes | **gap** |
| Contextual embedding | implemented, disabled | optional | reasonable |
| Embedding model | `bge-small-en-v1.5` (33 M, 384-dim) | finance-tuned bge-base | **largest fixable gap** |

## Recommendations

Ordered by expected impact / cost ratio. The **implementation lives at HEAD with the
sliding-window code** — pick #1 to revert that and try a more promising direction.

### 1. Pseudo-parents (vector-DB-native expansion) — preferred

Skip parent objects entirely. At ingestion, store on each child:
- `document_id` (already present)
- `sequence_index: int` — global index within the document

At retrieval time in `expand_to_parents`, for each reranked child:
- Query Qdrant for children with `document_id == r.document_id` and
  `sequence_index ∈ [n − R, n + R]` for radius R.
- Sort and stitch the neighbour texts; merge overlapping ranges across the top-k.

Properties:
- Window radius R becomes a **query-time parameter** — A/B radius 1, 2, 3, 5 from a
  single ingestion.
- No separate parent storage, no `child_ids` payload, no parent UUIDs. ~50 % fewer Qdrant
  points than current sliding-window state.
- Keeps the "skip parent embedding" win (parents don't exist).
- Trivial fix to the cross-doc bug class — neighbour query naturally filters by
  `document_id`.

For this dataset specifically, **radius 1 should be sufficient**: ground-truth evidence
text is 1,700–1,800 chars on average (mean / median), and one child + neighbours covers
~6,000 chars. We can confirm with a sweep once implemented.

### 2. Linearize tables before reranking

The cross-encoder currently scores raw markdown tables (`| col | col |`). Anecdotal in
existing failure analysis (`RETRIEVAL_ANALYSIS.md` §3) and supported by the Steven B
finding that table representation drives most of the recall gap on financial docs.
Concretely: in `reranker.py:rerank`, build pairs as
`(query, strip_markdown_for_embedding(r.text))` instead of `(query, r.text)`. One-line
change, no re-ingestion needed, reusable utility already exists in
`ingestion/embedder.py`.

### 3. Try `FinLang/finance-embeddings-investopedia` as the dense embedder

Drop-in for `bge-small-en-v1.5`. 768-dim instead of 384-dim, ~3× weights but still
CPU-feasible. Requires:
- Bumping `DENSE_DIM` constant in `pipeline.py` to 768.
- Updating `settings.embedding_model`.
- Re-ingestion (the only knob that requires it).

Expected lift on FinanceBench: 15–20 % relative recall@10 per the Snowflake / John Snow
Labs benchmarks. Bigger lever than anything chunking-side at this point.

### 4. Don't pursue radius >1 sliding window in current form

Bigger radius would partly close the per-block-context gap, but it amplifies the merge
step's slot-consumption problem. Pseudo-parents (rec. #1) are strictly better — the
window is dynamic, no merge needed, no wasted parent storage.

## Files modified during this experiment

- `src/rag_engine/ingestion/chunker.py` — sliding-window chunker
- `src/rag_engine/ingestion/pipeline.py` — partition + payload-only parent upsert
- `src/rag_engine/retrieval/search.py` — overlap-merging `expand_to_parents` + cross-doc fix
- `src/rag_engine/models/schemas.py` — `child_ids`, `start_index`
- `src/rag_engine/retrieval/expander.py` — bonus fix: `api_key=""` no longer falls through to `.env`
- `tests/test_chunker.py`, `test_pipeline.py`, `test_search.py` — updates + cross-doc regression test
- `scripts/compare_retrieval.py` — per-question diff tool
- `eval/results/47a36e22f0a8_*.json` — fresh QE-off baseline
- `eval/results/c7eefda59379_*.json` — sliding-window run pre-bugfix (kept for the record)
- `eval/results/a62c6e74702b_*.json` — sliding-window run post-bugfix (canonical experiment)
- `eval/results/baseline_failures.md`, `sliding_window_comparison_v2.md`

## Sources

- LlamaIndex Basic Strategies — <https://developers.llamaindex.ai/python/framework/optimizing/basic_strategies/basic_strategies/>
- "Advanced RAG 01: Small-to-Big Retrieval", Sophia Yang — <https://medium.com/data-science/advanced-rag-01-small-to-big-retrieval-172181b396d4>
- "LangChain ParentDocumentRetriever — Revisited", O. Levy — <https://medium.com/data-science/langchains-parent-document-retriever-revisited-1fca8791f5a0>
- Pinecone, Chunking Strategies for LLM Applications — <https://www.pinecone.io/learn/chunking-strategies/>
- Weaviate, Chunking Strategies for RAG — <https://weaviate.io/blog/chunking-strategies-for-rag>
- Snowflake, "Long-Context Isn't All You Need: How Retrieval & Chunking Impact Finance RAG" — <https://www.snowflake.com/en/engineering-blog/impact-retrieval-chunking-finance-rag/>
- "Building a Financial RAG System Pt 5/6", Steven B — <https://medium.com/@steveinatorx_49018/building-a-financial-rag-system-pt-5-how-i-fixed-chunking-to-reach-90-recall-7f1158e934a9>
- "Best Embedding Models for Financial RAG", deeprightai — <https://deeprightai.substack.com/p/best-embedding-models-for-financial>
- Anthropic, Contextual Retrieval — <https://www.anthropic.com/news/contextual-retrieval>
- FinanceMTEB / FinE5 — <https://huggingface.co/FinanceMTEB/FinE5>
- FinLang / finance-embeddings-investopedia — <https://huggingface.co/FinLang/finance-embeddings-investopedia>
- FinMTEB paper — <https://arxiv.org/html/2502.10990v1>
