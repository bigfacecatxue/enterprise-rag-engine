# Parent-Child Chunking Research & Experiments

## Summary

Three rounds of experiments on FinanceBench, all with query expansion **off** so
deltas are attributable to chunking / expansion only. Same 84 PDFs, same
hybrid + reranker stack, same eval harness.

| Run | Strategy | pass@5 | pass@10 | pass@20 |
|---|---|---|---|---|
| `47a36e22f0a8` | Baseline (fixed-bucket parents, ~5 children/parent) | 71.33 | **82.00** | **90.00** |
| `c7eefda59379` | Sliding window radius 1 (with cross-doc merge bug) | 66.00 | 74.00 | 78.67 |
| `a62c6e74702b` | Sliding window radius 1 (post-bugfix) | 67.33 | 76.67 | 81.33 |
| `d0cd27e4d877` | Pseudo-parents radius 1 (vector-DB-native) | 67.33 | 76.67 | 81.33 |
| `4f6901ae90a7` | **Pseudo-parents radius 2** (default) | **76.00** (+4.67) | **84.00** (+2.00) | 87.33 (−2.67) |
| `776d52dd47b0` | Pseudo r=2 + linearized reranker input (reverted) | 73.33 (−2.67) | 84.00 (=) | 88.00 (+0.67) |
| `defc656da46b` | Pseudo r=2 + FinLang 768-dim embedder (reverted) | 68.67 (−7.33) | 81.33 (−2.67) | 85.33 (−2.00) |

**Verdict:** Pseudo-parents at radius 2 beats baseline at the production gate
(pass@10) and at pass@5. The pass@20 dip (−2.67) is acceptable because the
production retrieval cap is `rerank_top_n=5` and the LLM-generation gate runs
on pass@10. Default is now `expand_radius=2`.

## Architecture: pseudo-parents vs the alternatives

### Current (pseudo-parents, vector-DB-native)
- Each child carries `sequence_index: int` (its global position within its
  document).
- **No parent objects** in Qdrant. Total points = number of children only.
- `expand_to_neighbours` queries Qdrant at retrieval time:
  `document_id == D AND sequence_index ∈ [n − R, n + R]` for each reranked
  child, then merges overlapping ranges *within the same document* and
  concatenates child texts in order.
- Window radius `R` is a query-time setting (`settings.expand_radius`). A/B
  any radius without re-ingestion.

### Previous (sliding-window parents)
- Each child got its own parent (1:1) whose payload listed `child_ids` and
  `start_index`. Parents upserted with `vector={}` (payload-only).
- Equivalent to pseudo-parents r=1 at the metric level but stored ~33k
  redundant parent objects. Hit a real cross-doc merge bug because parent
  metadata didn't carry `document_id` to the merge step.

### Original (fixed-bucket parents)
- Children grouped into ~5-child buckets at chunking time; one parent
  emitted per bucket; both parent and child embedded.
- Static window. Required re-ingestion to change bucket size. Embedded
  ~25–30 % of vectors that were never queried.

## Experimental arc (chronological)

### Round 1 — sliding-window radius 1 + skip parent embedding

Replaced fixed-bucket grouping with each-child-gets-own-parent, parent text =
`[c_{n−1}, c_n, c_{n+1}]`. Skipped parent embedding (parents upserted
payload-only). Initial result regressed to pass@10 = 0.7400. Inspection of
3M's regressions found the cause: a **cross-document merge bug** — the
merge step sorted parents by `start_index` only, so a parent at start=5 in
3M's 2018 10-K could merge with a parent at start=5 in 3M's 2022 10-K
(each document numbers children from 0). Fix: include `document_id` in the
merge predicate. Regression test added.

Post-bugfix: pass@10 = 0.7667, still −5.33 vs baseline.

### Round 2 — pseudo-parents radius 1

Same metric outcome as Round 1 post-bugfix (byte-for-byte: 0 questions
differ across all 150). Confirmed sliding-window-style parent objects added
no signal beyond what query-time neighbour expansion provides. Architectural
simplifications kept: no `child_ids`/`start_index` payload, no parent UUIDs,
~50 % fewer Qdrant points than Round 1, dynamic radius.

### Round 3 — pseudo-parents radius 2

Same collection as Round 2, just `EXPAND_RADIUS=2` at eval time — no
re-ingestion. Each merged window covers 5 children (~10k chars) ≈ baseline
parent size. Result: pass@5 +4.67, pass@10 +2.00, pass@20 −2.67. **5 questions
rescued, 2 regressed at pass@10**. Rescued questions are mostly the
"permanent failure" pattern from `RETRIEVAL_ANALYSIS.md`:

- AmEx debt securities (SPECIFIC_FACT)
- Boeing legal battles (SPECIFIC_FACT)
- PepsiCo legal battles (SPECIFIC_FACT)
- Corning effective tax rate change (TREND/METRIC)
- Walmart FY income statement (STMT_REF)

The 2 regressions (3M analyst question, AmEx geographies) want very broad
doc coverage — they lose at @5/@10 because r=2 concentrates more children
per slot at the cost of total distinct doc regions.

### Round 4 — linearize tables before reranking (reverted)

Tested on top of Round 3: in `reranker.py:rerank`, replaced
`(query, r.text)` pair construction with
`(query, strip_markdown_for_embedding(r.text))` so the cross-encoder sees
the same natural-language form as the embedder, while keeping the original
markdown in the output for downstream LLM context. One-line change, no
re-ingestion. Run `776d52dd47b0`.

vs Round 3 (`4f6901ae90a7`):

| Metric | r=2 raw md | r=2 linearized | Delta |
|---|---|---|---|
| pass@5  | 76.00 | 73.33 | **−2.67** |
| pass@10 | 84.00 | 84.00 | 0.00 |
| pass@20 | 87.33 | 88.00 | +0.67 |

At pass@10 the totals tied but the *passing set* shifted: 2 rescued (3M
analyst question — one of Round 3's two regressions vs baseline; Ulta
debt securities), 2 regressed (Adobe FY15-16 operating-income change;
Verizon capital intensity).

Reverted because it isn't a strict improvement and the pass@5 dip is
real. Likely explanation: `bge-reranker-v2-m3` was trained with substantial
markdown / structured-text exposure, so it's not as confused by raw
`| col | col |` syntax as the literature predicts. The bigger wins from
table linearization in published benchmarks were on dense embedders
(which we already do) and on smaller / older cross-encoders. Worth
revisiting only if we swap to a different reranker (e.g. an LLM-based
one) where markdown handling is uncertain.

### Round 5 — swap dense embedder to FinLang/finance-embeddings-investopedia (reverted)

Field literature claims +15-20 % recall@10 on finance benchmarks for
finance-tuned dense embedders, with the larger Fin-E5 (e5-mistral-7b)
reportedly hitting +30 % on FinanceBench in the Snowflake benchmark.
Fin-E5 itself is 7 B params (~14 GB FP16) — does not fit on this CPU-only
machine. **`FinLang/finance-embeddings-investopedia`** is the practical
drop-in: `bge-base-en-v1.5` finetune, 110 M params, 768-dim, peaks at
1.0 GB RSS, batch-32 embed at 8 ms/text.

Wired in via a new sentence-transformers fallback in `Embedder` (the
backend auto-detects: FastEmbed for models in its supported list,
sentence-transformers otherwise). `embedding_model` →
`FinLang/finance-embeddings-investopedia`, `DENSE_DIM` → 768. Re-ingested
all 84 PDFs (~6.5 hours; ST on CPU is ~3× slower than FastEmbed's ONNX
runtime). Run `defc656da46b`.

vs prior best (`4f6901ae90a7`, pseudo r=2 + bge-small):

| Metric | bge-small | FinLang | Delta |
|---|---|---|---|
| pass@5  | 76.00 | 68.67 | **−7.33** |
| pass@10 | 84.00 | 81.33 | **−2.67** |
| pass@20 | 87.33 | 85.33 | **−2.00** |

6 rescued / 10 regressed at pass@10. The rescue/regression split was
*highly* informative — it splits cleanly by question type:

**Rescued (all conceptual / narrative):**
- 3M analyst question (broad framing)
- AmEx geographies of operations (concept)
- AmEx gross-margin drivers (narrative)
- Block cash-flow question (concept)
- Pfizer geographic revenue drop (narrative)
- Ulta debt securities (concept)

**Regressed (all specific numerical extraction):**
- Adobe FY15→FY16 operating income, Coca-Cola FY2021 COGS%, Lockheed
  2-year revenue CAGR, MGM total assets / interest coverage, Pfizer
  10-K acquisitions list, Verizon capex/debt, Walmart FY income statement,
  AmEx debt securities (numerical lookup form).

**Root cause: domain mismatch.** From the model card:

> "trained using our open-sourced finance dataset from
> [https://huggingface.co/datasets/FinLang/investopedia-embedding-dataset](...)"

FinLang is fine-tuned on **Investopedia educational content**, not SEC
filings. Investopedia explains *concepts* in plain English ("what is a
quick ratio?"). SEC 10-Ks are dense, table-heavy, legal-flavored, and
FinanceBench questions overwhelmingly want specific numbers extracted
from financial statements. The model improves at the former and degrades
at the latter — net regression because FinanceBench skews numerical.

The literature's "+15-20 %" claim was on FinMTEB / finance-concept
benchmarks, not FinanceBench. The Snowflake +30 % was on Fin-E5
specifically (mistral-7b, trained on a synthesized SEC corpus) — not on
this Investopedia finetune.

Reverted. Code revert is small (config + DENSE_DIM + test fixtures);
the sentence-transformers fallback in `Embedder` is kept since it's
clean infrastructure and enables future model swaps without further
plumbing. Re-ingested with bge-small to restore the canonical state.

**Implication:** there is no obvious CPU-feasible finance-tuned dense
embedder *trained on filings* available right now. Real options to
unlock this lever require either (a) GPU/cloud to run Fin-E5, or
(b) a finance bge variant trained on actual 10-K data (none surveyed
to date). Until then, `bge-small-en-v1.5` is the best CPU choice for
this dataset.

## Why radius 1 alone wasn't enough — the per-block-context mechanism

Hard-won understanding from Rounds 1 and 2:

The eval metric is bag-of-words **content-word recall** over the
concatenation of `chunks[:K]` (`metrics.evidence_found`, threshold 0.7). If
70 % of the evidence's content words appear *anywhere* in the concatenated
top-K blocks, the question passes. The metric is order-invariant and
position-invariant.

Same top-20 reranked children in baseline and pseudo-parents r=1, but:

- Baseline parent = ~5 children → each top-K slot carries the reranked
  child + ~3–4 *neighbour* children of context.
- Pseudo-parents r=1 window = 3 children → each slot carries the reranked
  child + only 2 neighbours.

When the evidence's content words physically live in a child that is a
**neighbour of a top-reranked child but not itself in the top-20**, baseline
catches it (its wider parent reaches further left/right), r=1 narrowly
misses (window stops one child short). r=2 restores baseline-equivalent
neighbour reach.

So the gap was never about "fixed bucket vs dynamic" or about
`expand_to_parents` vs `expand_to_neighbours` semantics. It was a
**window-radius mismatch with the underlying retrieval miss rate**: when the
reranker's top-20 doesn't include every evidence-bearing child, you depend
on parent expansion to reach the missing one, and a 3-child window simply
doesn't reach as far as a 5-child window.

Implication: this experiment's signal points firmly at **retrieval-quality
levers** (table linearization for the reranker, finance-tuned embedder)
rather than further chunking gymnastics. The pseudo-parents architecture
gives us radius as a query-time knob for free, but the next gain has to
come from the reranker actually finding evidence-bearing children more often.

## What the field actually uses

| Framework | Pattern | How parents are produced |
|---|---|---|
| LangChain | `ParentDocumentRetriever` | Pre-defined parent chunks in a separate doc store; child stores `parent_id`. **Static** window. |
| LlamaIndex | `SentenceWindowNodeParser` | Each child = one sentence; metadata carries surrounding **5 sentences on each side** (radius 5); window swapped in via `MetadataReplacementPostProcessor`. **Dynamic.** |
| **Vector-DB native ("pseudo-parents") — what this repo now uses** | Per-child `document_id` + `sequence_index`; query-time stitch of ±R neighbours. | **Dynamic, no parent objects.** |

Recurring numbers across Pinecone, Weaviate, LlamaIndex, Snowflake, Databricks docs:

- Child chunk: 256–512 tokens (or 100–500). LlamaIndex default 1024.
- Overlap: 10–20 % of chunk size.
- Parent / window: 500–2000 tokens, or "the document section the child belongs to."
- Top-k: scale with chunk size (chunk 1024 → k=2; chunk 512 → k=4). Snowflake
  found top-50 > top-10 on FinanceBench-style queries.

### Findings specific to financial documents

1. **Structure-aware chunking beats fixed splits by 5–10 points** (Snowflake,
   ~500 queries on 23k 10-K/10-Q filings).
2. **Table linearization** is the single biggest lever: Steven B (Medium,
   "Building a Financial RAG System Pt 5/6") reports recall **52.6 % → 87.7 %**
   purely by linearizing HTML/markdown tables. Already done at embedding time
   in this repo (`embedder.strip_markdown_for_embedding`); **not yet done
   for the cross-encoder reranker** — see "Recommendations".
3. **Embedding model**: generic `bge-large` ≈ 0.52 Recall@10 on FinanceBench;
   finance-tuned `Fin-E5` ≈ 0.68 (+30 % relative). Fin-E5 is e5-mistral-7b
   (~14 GB FP16) — cannot run on this machine. Practical drop-in:
   `FinLang/finance-embeddings-investopedia` (110 M params, 768-dim,
   bge-base finetune). Reports 15–20 % recall lift.
4. **Anthropic Contextual Retrieval**: hybrid alone −49 % retrieval failures,
   with rerank −67 %. Already implemented and disabled in this repo.

## How this repo lines up

| Knob | Current | Field consensus | Verdict |
|---|---|---|---|
| Child size | 2,000 chars (~500 tok) | 256–512 tok | ✓ |
| Parent / window radius | **2 (5 children, ~10k chars)** | 500–2000 tok | ✓ |
| Overlap | 200 chars (~10 %) | 10–20 % | ✓ |
| Hybrid (dense + BM25) | yes | yes | ✓ |
| Cross-encoder rerank | `bge-reranker-v2-m3` | yes | ✓ |
| Table linearization (embedding) | yes | best practice | ✓ |
| Table linearization (reranker) | no (raw markdown to cross-encoder) | yes (in lit.) | tested → reverted (Round 4) |
| Contextual embedding | implemented, disabled | optional | reasonable |
| Embedding model | `bge-small-en-v1.5` (33 M, 384-dim) | finance-tuned filings-trained model | tested FinLang Investopedia → reverted (Round 5); only Fin-E5-class models trained on filings would help, and they need a GPU |

## Recommendations (next steps)

The chunking-side gains are landed (pseudo-parents r=2). The
single-machine retrieval-side levers we tested (linearized reranker
input, FinLang embedder) both regressed and were reverted. Remaining
options, in order of expected impact:

### 1. Run Fin-E5 (or another filings-trained embedder) on a GPU

Fin-E5 is the only published embedder with a confirmed +30 % FinanceBench
recall@10 lift. Requires ~14 GB FP16, so a small cloud GPU (e.g. one
T4/A10) plus a one-off batch ingest. The sentence-transformers fallback
already in `Embedder` would handle this with no code changes — just
swap `embedding_model` and re-ingest from the GPU machine, then point
the prod query path at the resulting collection. Biggest expected win;
biggest infra step.

### 2. Tune `expand_radius` further

`R=2` is the sweet spot for pass@5/@10 on this dataset, but `R=3` (7 children
per window, ~14k chars) might lift @5 further at greater @20 cost.
Trivial to test: `EXPAND_RADIUS=3 python -m rag_engine.eval.runner ...`.

### 3. Revisit reranker once we change the reranker

Round 4 showed `bge-reranker-v2-m3` handles raw markdown tables well
enough that linearization didn't help. If the cross-encoder ever changes
(e.g. to an LLM-based reranker), retest table linearization at the same
time — different rerankers have different markdown tolerance.

## Files

Code (all current with pseudo-parents + radius 2 + bge-small):
- `src/rag_engine/config.py` — `expand_radius: int = 2`, `embedding_model = "BAAI/bge-small-en-v1.5"`
- `src/rag_engine/ingestion/chunker.py` — children-only emission with `sequence_index`
- `src/rag_engine/ingestion/pipeline.py` — payload indexes on `document_id` + `sequence_index`
- `src/rag_engine/ingestion/embedder.py` — auto-detects FastEmbed vs sentence-transformers backend (kept after Round 5 revert; enables future model swaps without further plumbing)
- `src/rag_engine/retrieval/search.py` — `expand_to_neighbours(client, ..., radius=None)`
- `src/rag_engine/models/schemas.py` — `sequence_index: int` on `ChunkMetadata`

Tests (`tests/`): `test_chunker.py`, `test_pipeline.py`, `test_search.py`,
`test_engine.py`, `test_eval_runner.py`, `test_expander.py`,
`test_embedder.py` — 188 passing.

Eval artifacts (gitignored, regeneratable):
- `eval/results/47a36e22f0a8_*` — baseline
- `eval/results/c7eefda59379_*` — sliding window pre-bugfix
- `eval/results/a62c6e74702b_*` — sliding window post-bugfix
- `eval/results/d0cd27e4d877_*` — pseudo-parents r=1
- `eval/results/4f6901ae90a7_*` — pseudo-parents r=2 (canonical)
- `eval/results/776d52dd47b0_*` — Round 4: linearized reranker (reverted)
- `eval/results/defc656da46b_*` — Round 5: FinLang embedder (reverted)
- `eval/results/baseline_failures.md`
- `eval/results/sliding_window_comparison_v2.md`
- `eval/results/pseudo_parents_r1_vs_baseline.md`
- `eval/results/pseudo_parents_r2_vs_baseline.md`
- `eval/results/linearized_reranker_vs_r2.md`
- `eval/results/finlang_vs_r2.md`

Tooling: `scripts/compare_retrieval.py` — per-question diff between two runs.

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
