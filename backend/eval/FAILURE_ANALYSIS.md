# Failure Analysis (December 2026)

Why the current pipeline gets FinanceBench questions wrong, and what to do next.
`RETRIEVAL_ANALYSIS.md` and `GENERATION_ANALYSIS.md` describe older pipelines (April 2026).

- **Dataset**: FinanceBench, 150 questions
- **Retrieval run**: `14d172e0fdad` (2026-12-21)
- **Answers**: `results/search_loop.json`, single-search side (2026-12-21)
- **Pipeline**: turbopuffer hybrid search, `voyage-4-large`, query expansion, filing
  selection, `rerank-3`, top 5 chunks plus 2 neighbours on each side, `claude-sonnet-4-6`
- **Judge**: `claude-sonnet-5-5`

## Summary

| Measure | Result |
|---|---|
| Correct answers | **128/150** |
| Any evidence page, top 10 | 143/150 |
| Any evidence page, top 5 (what the LLM gets) | 135/150 |
| Every evidence page, top 5 | 128/150 (127 without a mislabelled page, see below) |

The pipeline is good enough for now. Only about 9 of the 22 failures are problems in the
system itself; the rest come from scoring, reference answers and differing definitions.

## The 22 failures

| Cause | Count | Questions |
|---|---|---|
| Needed data not retrieved | 6 | See the next section |
| Weak or debatable conclusion | 3 | J&J EPS growth, 3M and CVS capital intensity |
| Different but defensible definition | 10 | 3M and Amcor quick ratio, AES inventory turnover and ROA, Corning and PayPal working capital, Best Buy store count and top category, MGM interest coverage, PepsiCo restructuring |
| Reference answer looks wrong | 2 | Pfizer Upjohn cost ($77.78M; 10% of $700M is $70M), Pfizer Upjohn spin-off (completed in 2020) |
| Scoring bug | 1 | Best Buy cash flow: $1,824M rejected against "$1.8 bn" |

This sorting was done by hand and involves judgement, mostly between the middle three rows.

One answer marked correct is wrong: in Amazon FY2017 days payable, the model computed
16,047 - 11,461 as 3,586 (it is 4,586). The result fell within the 1% tolerance, which
overruled the judge. With both scoring errors fixed, the total stays at 128.

## Retrieval failures

| Question | Missing | Cause |
|---|---|---|
| Corning FY2020 days payable (`10130`) | Income statement | Second table; 1 chunk outside the window |
| J&J FY2022 inventory turnover (`00711`) | Income statement | Second table; 1 chunk outside the window |
| Adobe FY2015 cash flow ratio (`04735`) | Balance sheet | Second table; 9 chunks away |
| Ulta Q4 buybacks (`00605`) | Q4 repurchases | A right page is in the top 10, not the top 5 |
| American Express regions (`01028`) | Regions table | A right page is in the top 10, not the top 5 |
| JPMorgan 2021 Q1 per share (`02119`) | Tangible book value | Not in the top 20 |

**Second table missing.** A calculation can need two statements on two pages. The search
finds one, and neighbours only help when the other is very close. Neighbours are counted in
chunks, not characters, and some chunks are nearly empty (a heading, or a 41-character
picture marker), so "2 chunks" can be very little text.

**The headline metric hides this.** "Any evidence page" passes a question when one of its
pages is found, so Corning, J&J and Adobe all count as successes. For the 35 questions with
several evidence pages, the top 5 has any page for 33 but every page for only 26.

**Some page labels are one too low.** A chunk that starts with the previous page's footer
gets that page's number. Corning's "page 70" chunk is really page 71, so the metric counted
page 70 as found. How common this is has not been checked.

The 7 questions with no right page in the top 10 are a different group: 6 need only one
page, and 6 of the 7 were still answered correctly from other pages.

## Search loop: tested, not adopted

Letting Claude check the sources and search again scored 132/150: 4 gained (Adobe, Corning,
J&J inventory, Ulta), 0 lost. The gain could be chance (exact McNemar p = 0.125), and median
Claude time per question rose from 8 s to 18 s. It did not help American Express or
JPMorgan, where the check reported nothing missing.

## Recommended enhancements

None of these has been built or tested.

### 1. Query router for multi-table questions

Detect questions that need several statements, and run one search per statement (for
example, "cash flow from operations / current liabilities" searches the cash flow statement
and the balance sheet). Other questions keep the current single search and its speed.

**Why not now:** there is too little data. Only 35 questions have several evidence pages,
and only 3 failed because a second table was missing. That is too few to tune a router or
to show that it helps.

**Before building it:** collect more multi-table questions, keep some aside for testing, and
measure *every* evidence page at top 5, plus single-table questions to catch regressions.

### 2. Smaller retrieval changes

- Expand neighbours by characters instead of chunks, or merge tiny chunks. Targets Corning
  and J&J.
- Send 10 chunks instead of 5 (`RERANK_TOP_N`). Targets Ulta and American Express, with a
  longer prompt.
- Fix page labels for chunks that start with a footer. This also corrects citations.

### 3. Evaluation and answers

- Report "every evidence page at top 5" next to the current metrics.
- Compare numbers at the reference's own precision, and don't let the tolerance excuse
  arithmetic errors.
- Do arithmetic in code instead of in the model's text.
- Ask for a clear yes or no, the definition used, and the date of any guidance.
- Flag disputed references and report scores with and without them. Don't tune prompts to
  match their definitions.
