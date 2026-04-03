# Generation Evaluation Analysis

## Summary

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **Faithfulness** | **0.82** | Are answer claims supported by retrieved contexts? |
| **Answer Relevancy** | **0.81** | Does the answer address the question? |
| **Context Precision** | **0.57** | Are retrieved contexts relevant to the question? |
| **Context Recall** | **0.80** | Do retrieved contexts cover the ground truth? |

- **Eval run**: `f169ca7b0ea2` (2026-04-03)
- **Questions evaluated**: 129 / 133 pass@10 (4 failed due to API overload)
- **Retrieval cache**: `e8e5d1c86ea3_retrieval.json` (88.7% pass@10, expansion-only)
- **Generation model**: `claude-sonnet-4-6` (temperature=0.0)
- **Eval judge model**: `claude-sonnet-4-6`
- **Generation gate**: PASSED (0.82 faithfulness vs 0.3 threshold)

## Score Distribution

| Metric | Perfect (1.0) | High (0.7-1.0) | Mid (0.3-0.7) | Low (<0.3) |
|--------|:---:|:---:|:---:|:---:|
| Faithfulness | 72 | 35 | 9 | **13** |
| Answer Relevancy | 61 | 39 | 25 | 4 |
| Context Precision | 40 | 24 | 27 | **38** |
| Context Recall | 94 | 4 | 10 | **21** |

## Failure Pattern Analysis

### Pattern 1: Computation Errors (12/13 low-faithfulness questions)

The dominant failure mode: the model has the right context (high context recall)
but produces wrong numerical answers. These are financial computation questions
(ratios, CAGR, margins, working capital) where the model shows its work but
arrives at incorrect values.

Faithfulness=0.0 because the extracted claims (numerical results) cannot be
verified against the context — the context has raw data, not the computed answer.

**Examples:**
- Activision Blizzard: fixed asset turnover ratio (ground truth: 24.26)
- Lockheed Martin: net working capital (ground truth: $5818.00)
- Lockheed Martin: 2-year revenue CAGR (ground truth: 0.4%)
- PepsiCo: EBITDA less capex (ground truth: $9068.00)
- Walmart: days payable outstanding (ground truth: 42.69)
- Walmart: 3-year average EBITDA margin (ground truth: 6.2%)
- Corning: 3-year average operating margin (ground truth: 10.3%)

**Root cause**: LLMs are unreliable at multi-step arithmetic. The model extracts
the right numbers from context but computes incorrectly.

**Potential fix**: Add a computation verification step — extract numbers from
context, perform calculations programmatically, then have the LLM format the
result. Or use tool-use / code interpreter for arithmetic.

### Pattern 2: Missing Evidence in Context (21 low context recall)

20 of 21 low-recall questions still produce faithful answers (faithfulness >= 0.3)
— the model correctly says "I cannot answer" or gives partial answers. This is
good behavior: the model doesn't hallucinate when context is insufficient.

These failures are upstream retrieval issues (wrong chunks retrieved), not
generation issues.

**Examples of correct refusal:**
- Adobe: operating cash flow ratio — "I cannot answer based on available documents"
- Coca-Cola: FY2017 ROA — "The context does not include FY2017 net income"
- Pfizer: PP&E growth — "The context does not include PP&E data"

### Pattern 3: Low Context Precision (38 questions)

The weakest metric overall. Many retrieved contexts are not directly relevant to
the question. This is a retrieval/reranking issue — the reranker places
irrelevant chunks in the top 5.

This does not strongly affect answer quality when the relevant chunk IS present
(faithfulness remains high), but wastes context window and could confuse the model
on borderline cases.

## Key Findings

1. **Generation quality is strong** — faithfulness 0.82, relevancy 0.81. The LLM
   generates well-grounded, relevant answers when given good context.

2. **Computation is the main weakness** — 12/13 faithfulness failures are
   arithmetic errors on financial ratio/metric questions. This is a known LLM
   limitation, not a RAG pipeline issue.

3. **The model fails gracefully** — when context is insufficient (low recall),
   the model correctly refuses rather than hallucinating. 20/21 low-recall
   questions have faithfulness >= 0.3.

4. **Context precision needs improvement** — 38 questions have low precision,
   meaning irrelevant chunks are retrieved. This is a retrieval/reranking issue
   (see RETRIEVAL_ANALYSIS.md).

## Recommendations

1. **Computation verification** — For questions requiring arithmetic (ratios,
   margins, CAGR), add a programmatic calculation step using extracted numbers.
   This could be implemented via Claude's tool-use feature or a post-processing
   step. Targets 12 faithfulness failures.

2. **Reranker improvements** — Context precision (0.57) is the weakest metric
   and directly reflects reranker quality. See RETRIEVAL_ANALYSIS.md for
   reranker improvement options.

3. **Prompt engineering** — The current system prompt is minimal. Adding
   few-shot examples of financial calculations or explicit instructions to
   double-check arithmetic could reduce computation errors.
