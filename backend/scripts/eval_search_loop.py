"""Does letting Claude search again beat a single search? (FinanceBench)

    COLLECTION_NAME=financebench_voyage4 .venv/bin/python scripts/eval_search_loop.py

Both sides start from the service's own search and answer. In the loop, Claude then
reads the sources and searches again while something is missing, choosing the filing
for each search. When nothing is missing the loop keeps the first answer, so the two
sides can only differ on questions where it searched again.

Claude calls run on the subscription and are cached: after a usage limit, run the
same command again and it continues.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import time
from collections import Counter
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from rag_engine.config import settings
from rag_engine.eval.metrics import MetricEvaluator
from rag_engine.eval.models import FinanceBenchItem, MetricScores
from rag_engine.eval.runner import (
    _NO_API_KEY,
    _eval_expander,
    _eval_selector,
    _retrieval_models,
    load_dataset,
)
from rag_engine.ingestion.filing import describe_filing
from rag_engine.llm.claude_code import ClaudeCodeClient, UsageLimitError
from rag_engine.llm.generator import AnswerGenerator, format_context
from rag_engine.models.schemas import ChunkMetadata, SearchResult
from rag_engine.retrieval.engine import rank_chunks
from rag_engine.retrieval.search import expand_to_neighbours
from rag_engine.store import VectorStore, create_store

MAX_ROUNDS = 3  # times Claude may search again
SEARCHES_PER_ROUND = 2
NEW_CHUNKS_PER_SEARCH = 3

CHECK_SYSTEM = """\
You decide whether a financial research assistant has what it needs to answer a \
question from SEC filings, and search again if not. Judge only from the sources, \
never from your own knowledge."""

CHECK_PROMPT = """\
List the facts needed to answer the QUESTION, and whether the SOURCES contain each \
one. For a calculated figure, the facts are its inputs, for every year involved.

If a needed fact is missing, give up to {per_round} searches for it. Search text \
works best when it uses words the filing itself would use, such as a statement's \
title and its line items. Choose the number of the filing to search, or null for \
all of them. Don't repeat an earlier search. If nothing is missing, or more \
searching is unlikely to help, give no searches.

FILINGS OF {company}:
{filings}

EARLIER SEARCHES:
{history}

SOURCES:

{context}

QUESTION: {question}"""

CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {"type": "array", "items": {
            "type": "object",
            "properties": {"fact": {"type": "string"}, "found": {"type": "boolean"}},
            "required": ["fact", "found"],
            "additionalProperties": False,
        }},
        "searches": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "text": {"type": "string"}, "filing": {"type": ["integer", "null"]},
            },
            "required": ["text", "filing"],
            "additionalProperties": False,
        }},
    },
    "required": ["facts", "searches"],
    "additionalProperties": False,
}

_step: ContextVar[tuple[str, str]] = ContextVar("step")


class TimedClient(ClaudeCodeClient):
    """Saves how long each real call took; cached calls take no time."""

    def __init__(self, log: Path) -> None:
        super().__init__(cache_dir=settings.eval_llm_cache_dir)
        self._log = log

    def _invoke(self, *args: Any) -> Any:
        started = time.perf_counter()
        reply = super()._invoke(*args)
        question_id, step = _step.get()
        with self._log.open("a") as f:
            f.write(json.dumps([question_id, step, time.perf_counter() - started]) + "\n")
        return reply


class Test:
    def __init__(self, store: VectorStore, client: TimedClient) -> None:
        self.store, self.client = store, client
        self.embedder, self.reranker = _retrieval_models()
        self.generator = AnswerGenerator(
            client=client, api_key=_NO_API_KEY, raise_on_error=True  # type: ignore[arg-type]
        )
        self.judge = MetricEvaluator(client=client)
        self.collection = settings.collection_name

    async def first_search(self, item: FinanceBenchItem) -> list[SearchResult]:
        return await rank_chunks(
            store=self.store, query=item.question, company_name=item.company,
            embedder=self.embedder, reranker=self.reranker,
            expander=_eval_expander(), selector=_eval_selector(),
        )

    async def expand(self, hits: list[SearchResult]) -> list[SearchResult]:
        return await expand_to_neighbours(self.store, self.collection, hits)

    async def answer(self, item: FinanceBenchItem, sources: list[SearchResult], step: str) -> str:
        _step.set((item.question_id, step))
        # generate() blocks on the CLI, so it gets its own thread.
        return await asyncio.to_thread(
            lambda: asyncio.run(self.generator.generate(item.question, sources))
        )

    async def grade(self, item: FinanceBenchItem, answer: str, step: str) -> dict[str, Any]:
        _step.set((item.question_id, step))
        scores = MetricScores()
        await asyncio.to_thread(
            self.judge._grade_correctness, scores, item.question, answer, [], item.answer
        )
        return {"verdict": scores.correctness, "reason": scores.correctness_reason}

    async def search_again(
        self, item: FinanceBenchItem, hits: list[SearchResult]
    ) -> tuple[list[SearchResult], list[dict[str, Any]]]:
        """Search until nothing is missing. Returns all hits and what was searched."""
        filings = sorted(
            await self.store.list_filings(self.collection, item.company),
            key=lambda f: (f.fiscal_year or 0, f.filing_type, _describe(f)),
        )
        hits, rounds = list(hits), []
        history: list[str] = []
        for n in range(1, MAX_ROUNDS + 1):
            prompt = CHECK_PROMPT.format(
                per_round=SEARCHES_PER_ROUND, company=item.company, question=item.question,
                filings="\n".join(f"{i}. {_describe(f)}" for i, f in enumerate(filings, 1)),
                history="\n".join(history) or "none",
                context=format_context(await self.expand(hits)),
            )
            _step.set((item.question_id, f"check {n}"))
            reply = await asyncio.to_thread(
                self.client.run, prompt, model=settings.llm_model,
                system=CHECK_SYSTEM, schema=CHECK_SCHEMA,
            )
            searches = reply["searches"][:SEARCHES_PER_ROUND]
            rounds.append(reply)
            if not searches:
                break
            for search in searches:
                number = search["filing"]
                filing = filings[number - 1] if number and 0 < number <= len(filings) else None
                found = await self.store.hybrid_search(
                    self.collection, search["text"],
                    self.embedder.embed_query(search["text"]),
                    top_k=settings.retrieval_top_k, company_name=item.company,
                    document_ids=[filing.document_id] if filing else [],
                )
                seen = {h.chunk_id for h in hits}
                assert self.reranker
                best = self.reranker.rerank(search["text"], found, top_n=len(found))
                new = [r for r in best if r.chunk_id not in seen][:NEW_CHUNKS_PER_SEARCH]
                hits += new
                history.append(
                    f'- "{search["text"]}" in {_describe(filing) if filing else "all filings"}: '
                    f"added pages {sorted(r.metadata.page_number for r in new)}"
                )
        return hits, rounds

    async def run(self, item: FinanceBenchItem, hits: list[SearchResult]) -> dict[str, Any]:
        sources = await self.expand(hits)
        single = await self.answer(item, sources, "answer")
        all_hits, rounds = await self.search_again(item, hits)
        searched = len(all_hits) > len(hits)
        all_sources = await self.expand(all_hits) if searched else sources
        loop = await self.answer(item, all_sources, "answer again") if searched else single
        return {
            "question_id": item.question_id, "question": item.question,
            "expected": item.answer, "searched_again": searched, "rounds": rounds,
            "single": {"answer": single, **_found(item, sources),
                       **await self.grade(item, single, "judge")},
            "loop": {"answer": loop, **_found(item, all_sources),
                     **await self.grade(item, loop, "judge")},
        }


def _describe(filing: ChunkMetadata) -> str:
    return describe_filing(filing.filing_type, filing.fiscal_year, filing.period_end)


def _found(item: FinanceBenchItem, sources: list[SearchResult]) -> dict[str, Any]:
    pages = {
        p for s in sources if Path(s.metadata.source_file).name == item.source_doc
        for p in (s.metadata.page_numbers or [s.metadata.page_number])
    }
    wanted = set(item.evidence_pages)
    return {
        "a_page": bool(pages & wanted), "every_page": wanted <= pages,
        "characters": sum(len(s.text) for s in sources),
    }


def chance(gained: int, lost: int) -> float:
    """Exact McNemar test: how often luck alone gives a split at least this uneven."""
    n = gained + lost
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n
    return min(1.0, 2 * tail)


def report(rows: list[dict[str, Any]], log: Path) -> None:
    print(f"\n{len(rows)} questions; searched again on {sum(r['searched_again'] for r in rows)}")
    for side in ("single", "loop"):
        got = [r[side] for r in rows]
        print(f"{side:6} {dict(Counter(g['verdict'] for g in got))}"
              f" | a right page {sum(g['a_page'] for g in got)}"
              f", every right page {sum(g['every_page'] for g in got)}"
              f" | {sum(g['characters'] for g in got) // len(got)} characters of sources")
    right = [(r["single"]["verdict"] == "correct", r["loop"]["verdict"] == "correct", r)
             for r in rows]
    gained = [r["question_id"] for a, b, r in right if b and not a]
    lost = [r["question_id"] for a, b, r in right if a and not b]
    print(f"gained {len(gained)} {gained}\nlost {len(lost)} {lost}")
    print(f"probability by luck alone: {chance(len(gained), len(lost)):.3f}")

    seconds: dict[str, Counter[str]] = {"single": Counter(), "loop": Counter()}
    ids = {r["question_id"] for r in rows}
    for line in log.read_text().splitlines() if log.exists() else []:
        question_id, step, took = json.loads(line)
        if question_id in ids and step != "judge":
            seconds["loop"][question_id] += took
            if step == "answer":
                seconds["single"][question_id] += took
    for side, took in seconds.items():
        values = sorted(took.values())
        if values:
            print(f"{side:6} seconds in Claude per question: median {values[len(values) // 2]:.0f}"
                  f", slowest tenth over {values[int(len(values) * 0.9)]:.0f}")


async def main(max_questions: int, concurrency: int) -> None:
    items = load_dataset(Path(settings.eval_data_path) / "financebench.json")
    items = items[:max_questions] if max_questions else items
    out = Path(settings.eval_results_dir) / "search_loop.json"
    log = out.with_name("search_loop_seconds.jsonl")
    store = create_store()
    test = Test(store, TimedClient(log))
    rows: list[dict[str, Any]] = []
    slots = asyncio.Semaphore(concurrency)

    async def one(item: FinanceBenchItem, hits: list[SearchResult]) -> None:
        async with slots:
            try:
                rows.append(await test.run(item, hits))
            except UsageLimitError:
                raise
            except Exception as exc:
                logging.exception("%s failed", item.question_id)
                print(f"FAILED {item.question_id}: {exc!r}", flush=True)
                return
            print(f"{len(rows)}/{len(items)}", flush=True)

    try:
        async with asyncio.TaskGroup() as group:
            for item in items:
                group.create_task(one(item, await test.first_search(item)))
    except* UsageLimitError as group_error:
        print(f"Usage limit: {group_error.exceptions[0]}. Run again later to continue.")
    finally:
        await store.close()
        order = {item.question_id: n for n, item in enumerate(items)}
        rows.sort(key=lambda r: order[r["question_id"]])
        out.write_text(json.dumps(rows, indent=2))
        if rows:
            report(rows, log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--max-questions", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(main(args.max_questions, args.concurrency))
