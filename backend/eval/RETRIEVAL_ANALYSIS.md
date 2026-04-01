# Retrieval Evaluation Analysis

## Summary

| Metric | Baseline (no expansion) | With Query Expansion | Delta |
|--------|------------------------|---------------------|-------|
| pass@5 | 69.3% | 74.0% | +4.7% |
| pass@10 | **82.0%** | **88.7%** | **+6.7%** |
| pass@20 | 89.3% | 94.0% | +4.7% |

- **Eval run**: `e8e5d1c86ea3` (2026-04-01)
- **Baseline run**: `e6027db82d92` (82.0% pass@10, no query expansion)
- **Dataset**: FinanceBench, 150 questions across 84 SEC filings (10-K, 10-Q)
- **Query expansion model**: `claude-haiku-4-5` (~$0.003/query)

## What Query Expansion Fixed (14 questions rescued)

Query expansion successfully resolved **vocabulary gap** failures where financial
metric terms in the query didn't match document terminology:

- "quick ratio" -> retrieved chunks with "current assets", "current liabilities", "inventory"
- "capital-intensive" -> retrieved chunks with "capital expenditure", "total assets", "PP&E"
- "Free cashflow conversion" -> retrieved chunks with "operating cash flow", "net income"
- "liquidity profile" -> retrieved chunks with balance sheet items
- "operating margin" -> retrieved "operating income", "revenue"

**Rescued questions include:**
- 3M: quick ratio, capital intensity
- AMD, Amcor, Verizon: quick ratio / liquidity profile
- Adobe: free cashflow conversion
- American Express: operating margin, debt securities
- Boeing: legal battles (expanded to litigation terminology)
- CVS Health: capital intensity
- Microsoft: debt on balance sheet
- PepsiCo: legal battles
- Pfizer: PP&E growth, geographic revenue

## What Query Expansion Broke (4 questions regressed)

Query expansion caused 4 previously-passing questions to fail, likely due to
over-expansion introducing noise that pushed the correct chunks below rank 10:

1. **Adobe** (FY2015-FY2016 operating income change) - expansion may have diluted
   the specific year references
2. **American Express** (geographies) - simple factual query didn't need expansion
3. **Boeing** (improving gross margin) - over-expanded financial terms competed
   with the specific margin data
4. **MGM Resorts** (dividends to common shareholders) - simple factual query

**Potential fix**: Adaptive expansion — skip expansion for simple factual queries
that don't involve computed metrics.

## Remaining Failures (17 questions at pass@10)

### Breakdown by Pattern

| Pattern | Count | Description |
|---------|-------|-------------|
| TREND / multi-year | 10/17 | Questions comparing metrics across fiscal years |
| METRIC / computed | 8/17 | Questions about derived financial metrics |
| STMT_REF / table | 7/17 | Evidence is in financial statement tables |
| SPECIFIC_FACT | 3/17 | Specific factual lookups (dividends, geographies, debt types) |
| HYPOTHETICAL | 1/17 | Hypothetical scenario (JPMorgan bankruptcy) |

Note: Questions often have multiple patterns (e.g., "improving gross margin" is both TREND and METRIC).

### By Severity

- **8/17 pass@20**: Evidence IS in retrieved results but ranked 11-20 (reranking issue)
- **9/17 total MISS**: Evidence NOT found even in top 20 (retrieval gap)

### Detailed Failure List

| # | Company | Question (abbreviated) | Severity | Pattern |
|---|---------|----------------------|----------|---------|
| 1 | Adobe | Investment banker — revenue and EBIT from 10-K balance sheet | pass@20 | METRIC, STMT_REF |
| 2 | Adobe | Year-over-year change in operating income FY2015-FY2016 | pass@20 | TREND, METRIC |
| 3 | Adobe | Improving operating margin as of FY2022 | MISS | TREND, METRIC |
| 4 | American Express | Geographies of operations as of 2022 | pass@20 | SPECIFIC_FACT |
| 5 | American Express | What drove gross margin change in FY2022 | pass@20 | TREND, METRIC |
| 6 | Best Buy | Gross margins historically consistent | MISS | TREND, METRIC |
| 7 | Block | FY2016 working capital from balance sheet | MISS | METRIC, STMT_REF |
| 8 | Block | Cash flow statement — how much spent on others' stock | MISS | STMT_REF |
| 9 | Boeing | Improving gross margin as of FY2022 | MISS | TREND, METRIC |
| 10 | Corning | Balance sheet + income stmt — current ratio improvement | MISS | TREND, METRIC, STMT_REF |
| 11 | Corning | Effective tax rate change FY2021-FY2022 | pass@20 | TREND |
| 12 | CVS Health | FY2018 fixed asset turnover ratio | MISS | METRIC, STMT_REF |
| 13 | JPMorgan | Hypothetical bankruptcy — book value per share | MISS | HYPOTHETICAL |
| 14 | MGM Resorts | Dividends to common shareholders in FY2022 | MISS | SPECIFIC_FACT |
| 15 | MGM Resorts | Largest short-term debt investment type H1 FY2023 | pass@20 | SPECIFIC_FACT |
| 16 | Ulta Beauty | Registered debt securities on national exchange | pass@20 | SPECIFIC_FACT |
| 17 | Walmart | FY2018-FY2019 SG&A expense ratio from income statement | pass@20 | TREND, METRIC, STMT_REF |

## Root Cause Analysis

### 1. Financial Statement Tables Not Fully Retrieved (7/17)

Many failures involve evidence that lives in consolidated financial statement
tables (income statement, balance sheet, cash flow statement). These tables are
large, span multiple pages, and get split across chunks. The evidence is often a
single row or cell in a multi-page table.

**Why expansion doesn't help**: The query already maps to the right terminology
after expansion, but the embedding model (bge-small, 384-dim) can't distinguish
between the many table chunks that contain similar financial terms.

**Potential fix**: Financial statement table detection + dedicated chunking
strategy that keeps key financial statement sections intact.

### 2. Multi-Year Trend Questions (10/17)

Questions asking about trends or year-over-year changes require data from
multiple fiscal years. The retrieval system finds data for one year but may not
rank the comparison year's data high enough.

**Why expansion doesn't help**: The vocabulary gap is solved, but the system
retrieves chunks from only one year instead of both years needed for comparison.

**Potential fix**: Multi-query decomposition — split "FY2021 vs FY2022" into
separate retrieval queries for each year, then merge results.

### 3. Reranking Limitations (8/17 pass@20 but not pass@10)

8 failures are pass@20 — the evidence IS retrieved but ranked 11-20. The
cross-encoder reranker places it too low.

**Why**: The reranker sees the original query and the chunk text. For complex
questions (multi-part, trend analysis), the relevance signal is diluted across
multiple chunks that each contain partial information.

**Potential fix**: Increase rerank_top_n from 5 to 10 for production, or use a
financial-domain fine-tuned reranker.

### 4. Specific Fact Lookups (3/17)

Simple factual queries (dividends, geographies, debt types) that don't involve
computed metrics. These fail because the relevant information is buried in
disclosure sections rather than financial statements.

**Potential fix**: Better section-level metadata + section-aware retrieval.

## Recommendations for Further Improvement

Priority order to reach 90%+ pass@10:

1. **Adaptive query expansion** — Skip expansion for simple factual queries to
   prevent the 4 regressions. Could recover 4 questions → ~91.3% pass@10.

2. **Increase rerank_top_n** — Increasing from 5 to 10 for eval would directly
   capture the 8 pass@20 failures → ~94% pass@10 (but this is an eval config
   change, not a pipeline improvement).

3. **Multi-query decomposition for trend questions** — For queries involving
   year-over-year comparisons, decompose into per-year sub-queries and merge
   results. Targets the largest failure category (10/17).

4. **Financial statement chunking** — Improve table chunking to keep consolidated
   financial statements more intact, ensuring key line items stay together.
