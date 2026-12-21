"""Cascading 3-stage evaluation runner: parsing → retrieval → generation."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from rag_engine.config import settings
from rag_engine.eval.metrics import MetricEvaluator, evidence_found
from rag_engine.eval.models import (
    EvalResult,
    EvalRunSummary,
    FinanceBenchItem,
    MetricScores,
    ParsingResult,
    RAGOutput,
    RetrievalResult,
    StageReport,
)
from rag_engine.llm.claude_code import ClaudeCodeClient, UsageLimitError

if TYPE_CHECKING:
    from rag_engine.ingestion.embedder import Embedder
    from rag_engine.llm.generator import AnswerGenerator
    from rag_engine.models.schemas import SearchResult
    from rag_engine.retrieval.expander import QueryExpander
    from rag_engine.retrieval.reranker import Reranker
    from rag_engine.retrieval.selector import FilingSelector

logger = logging.getLogger(__name__)

# Gate thresholds
PARSING_GATE_THRESHOLD = 0.5
RETRIEVAL_GATE_THRESHOLD = 0.2
GENERATION_GATE_THRESHOLD = 0.3


def load_dataset(path: str | Path) -> list[FinanceBenchItem]:
    """Load a FinanceBench JSON file."""
    data = json.loads(Path(path).read_text())
    return [FinanceBenchItem(**item) for item in data]


def _mean(values: Iterable[float | None]) -> float | None:
    """Average of the scores that exist; None if there are none."""
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


# The pipeline checks for a key before it uses its client. With a client
# injected, the key itself is never sent anywhere.
_NO_API_KEY = "unused-eval-runs-on-subscription"


def _llm_client() -> ClaudeCodeClient:
    return ClaudeCodeClient(cache_dir=settings.eval_llm_cache_dir)


def _eval_generator() -> AnswerGenerator:
    from rag_engine.llm.generator import AnswerGenerator

    return AnswerGenerator(client=_llm_client(), api_key=_NO_API_KEY, raise_on_error=True)


def _eval_expander() -> QueryExpander:
    from rag_engine.retrieval.expander import QueryExpander

    return QueryExpander(client=_llm_client(), api_key=_NO_API_KEY, raise_on_error=True)


def _eval_selector() -> FilingSelector:
    from rag_engine.retrieval.selector import FilingSelector

    return FilingSelector(client=_llm_client(), api_key=_NO_API_KEY, raise_on_error=True)


@lru_cache(maxsize=1)
def _retrieval_models() -> tuple[Embedder, Reranker | None]:
    """Load the embedder and reranker once per run, not once per question."""
    from rag_engine.eval.rerank_cache import CachedReranker
    from rag_engine.ingestion.embedder import Embedder

    reranker = CachedReranker(settings.eval_rerank_cache) if settings.rerank_enabled else None
    return Embedder(), reranker


# --- Stage 1: Parsing ---


def run_parsing_stage(
    items: list[FinanceBenchItem],
    pdf_dir: Path,
    batch_size: int = 5,
) -> tuple[list[ParsingResult], StageReport]:
    """Parse PDFs and check if evidence text is found in the parsed output.

    Processes documents in batches to limit RAM usage.
    """
    from rag_engine.ingestion.parser import parse_pdf

    results: list[ParsingResult] = []

    # Group items by source_doc to avoid re-parsing the same PDF
    doc_to_items: dict[str, list[FinanceBenchItem]] = {}
    for item in items:
        doc_to_items.setdefault(item.source_doc, []).append(item)

    doc_names = list(doc_to_items.keys())
    parsed_cache: dict[str, str] = {}

    for batch_start in range(0, len(doc_names), batch_size):
        batch = doc_names[batch_start : batch_start + batch_size]
        logger.info(
            "Parsing batch %d-%d of %d documents",
            batch_start + 1,
            min(batch_start + len(batch), len(doc_names)),
            len(doc_names),
        )

        # Parse PDFs in this batch
        for doc_name in batch:
            if doc_name in parsed_cache:
                continue
            pdf_path = pdf_dir / doc_name
            if not pdf_path.exists():
                logger.warning("PDF not found: %s", pdf_path)
                parsed_cache[doc_name] = ""
                continue
            try:
                texts = parse_pdf(str(pdf_path))
                parsed_cache[doc_name] = "\n\n".join(texts)
            except Exception:
                logger.exception("Failed to parse %s", doc_name)
                parsed_cache[doc_name] = ""

        # Evaluate evidence for items in this batch
        for doc_name in batch:
            parsed_text = parsed_cache.get(doc_name, "")
            for item in doc_to_items[doc_name]:
                if not item.evidence_text:
                    results.append(ParsingResult(
                        question_id=item.question_id,
                        evidence_text=item.evidence_text,
                        found=True,
                        match_score=1.0,
                        parsed_text_snippet="(no evidence text to check)",
                    ))
                    continue

                found, score = evidence_found(parsed_text, item.evidence_text)
                snippet = ""
                if found and parsed_text:
                    # Find approximate location of evidence in parsed text
                    norm_evidence = " ".join(item.evidence_text.lower().split())
                    norm_parsed = " ".join(parsed_text.lower().split())
                    idx = norm_parsed.find(norm_evidence[:50])
                    if idx >= 0:
                        start = max(0, idx - 50)
                        end = min(len(norm_parsed), idx + len(norm_evidence) + 50)
                        snippet = norm_parsed[start:end]

                results.append(ParsingResult(
                    question_id=item.question_id,
                    evidence_text=item.evidence_text,
                    found=found,
                    match_score=score,
                    parsed_text_snippet=snippet[:500],
                ))

        # Free parsed text for completed batch to save RAM
        for doc_name in batch:
            parsed_cache.pop(doc_name, None)

    # Build stage report
    total = len(results)
    passed = sum(1 for r in results if r.found)
    recall = passed / total if total else 0.0
    gate_passed = recall >= PARSING_GATE_THRESHOLD

    report = StageReport(
        stage="parsing",
        total_questions=total,
        passed=passed,
        failed=total - passed,
        metric_averages={
            "evidence_recall": round(recall, 4),
            "avg_match_score": round(
                sum(r.match_score for r in results) / total if total else 0.0, 4
            ),
        },
        gate_passed=gate_passed,
        gate_threshold=PARSING_GATE_THRESHOLD,
        gate_value=round(recall, 4),
    )

    return results, report


# --- Stage 2: Retrieval ---


async def run_retrieval_stage(
    items: list[FinanceBenchItem],
    parsing_results: list[ParsingResult] | None = None,
    batch_size: int = 5,
) -> tuple[list[RetrievalResult], StageReport]:
    """Run retrieval for each question and check if evidence is in top-k chunks.

    Only evaluates questions that passed the parsing stage (if results provided).
    """
    from qdrant_client import AsyncQdrantClient

    # Filter to questions that passed parsing (index-based)
    if parsing_results is not None:
        passed_indices = {i for i, r in enumerate(parsing_results) if r.found}
        items = [item for i, item in enumerate(items) if i in passed_indices]

    if not items:
        logger.warning("No questions passed parsing gate — skipping retrieval")
        return [], StageReport(stage="retrieval", gate_passed=False)

    embedder, reranker = _retrieval_models()
    expander = _eval_expander()
    selector = _eval_selector()
    client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)

    results: list[RetrievalResult] = []

    try:
        for batch_start in range(0, len(items), batch_size):
            batch = items[batch_start : batch_start + batch_size]
            logger.info(
                "Retrieval batch %d-%d of %d questions",
                batch_start + 1,
                min(batch_start + len(batch), len(items)),
                len(items),
            )

            for item in batch:
                try:
                    result = await _retrieve_and_check(
                        item, client, embedder, reranker, expander, selector
                    )
                    results.append(result)
                except UsageLimitError:
                    raise
                except Exception as exc:
                    logger.exception("Retrieval failed for %s", item.question_id)
                    results.append(
                        RetrievalResult(question_id=item.question_id, error=repr(exc))
                    )
    finally:
        await client.close()

    # Build report. Questions where retrieval crashed are reported as errors
    # and left out of the rates, so they don't look like misses.
    scored = [r for r in results if not r.error]
    total = len(scored)
    rates = {
        f"{check}_at_{k}": round(
            sum(getattr(r, f"{check}_at_{k}") for r in scored) / total if total else 0.0, 4
        )
        for check in ("pass", "source", "page")
        for k in (5, 10, 20)
    }
    pass_10 = sum(r.pass_at_10 for r in scored)
    pass_10_rate = rates["pass_at_10"]
    gate_passed = pass_10_rate >= RETRIEVAL_GATE_THRESHOLD

    report = StageReport(
        stage="retrieval",
        total_questions=total,
        passed=pass_10,
        failed=total - pass_10,
        metric_averages={**rates, "errors": len(results) - total},
        gate_passed=gate_passed,
        gate_threshold=RETRIEVAL_GATE_THRESHOLD,
        gate_value=round(pass_10_rate, 4),
    )

    return results, report


async def _retrieve_and_check(
    item: FinanceBenchItem,
    client: object,
    embedder: object,
    reranker: object,
    expander: object | None = None,
    selector: object | None = None,
) -> RetrievalResult:
    """Retrieve sources for a question as the service does; check them for evidence."""
    from rag_engine.retrieval.engine import rank_chunks
    from rag_engine.retrieval.search import expand_to_neighbours

    ranked = await rank_chunks(
        client=client,  # type: ignore[arg-type]
        query=item.question,
        company_name=item.company,
        top_n=20,
        embedder=embedder,  # type: ignore[arg-type]
        reranker=reranker,  # type: ignore[arg-type]
        expander=expander,  # type: ignore[arg-type]
        selector=selector,  # type: ignore[arg-type]
    )

    def contains_evidence(sources: list[SearchResult]) -> bool:
        if not item.evidence_text:
            return True
        # Check concatenated chunks: evidence often spans several of them
        return evidence_found(" ".join(s.text for s in sources), item.evidence_text)[0]

    def covers_evidence_page(sources: list[SearchResult]) -> bool:
        pages = {
            p for s in sources for p in (s.metadata.page_numbers or [s.metadata.page_number])
        }
        return not pages.isdisjoint(item.evidence_pages)

    checks: dict[str, bool] = {}
    sources: dict[int, list[SearchResult]] = {}
    for k in (5, 10, 20):
        # Cut to k first, then add neighbours: the service's order. The other way
        # round, "top 5" would hold about twice the text the LLM really gets.
        sources[k] = await expand_to_neighbours(
            client=client,  # type: ignore[arg-type]
            collection_name=settings.collection_name,
            results=ranked[:k],
        )
        from_source = [
            s for s in sources[k]
            if Path(str(s.metadata.source_file)).name == item.source_doc
        ]
        checks[f"pass_at_{k}"] = contains_evidence(sources[k])
        checks[f"source_at_{k}"] = contains_evidence(from_source)
        checks[f"page_at_{k}"] = covers_evidence_page(from_source)

    return RetrievalResult(
        question_id=item.question_id,
        retrieved_chunks=[s.text for s in sources[5]],  # for inspection and reuse
        **checks,
    )


# --- Stage 3: Generation ---


async def run_generation_stage(
    items: list[FinanceBenchItem],
    retrieval_results: list[RetrievalResult] | None = None,
    retrieval_cache_path: str | Path = "",
    concurrency: int = 0,
) -> tuple[list[EvalResult], StageReport]:
    """Run full RAG pipeline and score with LLM-as-judge metrics.

    Only evaluates questions that passed the retrieval stage (if results provided).
    When retrieval_cache_path is set, reuses cached chunks instead of re-running
    retrieval (skips embed/search/rerank).
    """
    # Load cached retrieval results if provided
    cached_chunks_by_idx: dict[int, list[str]] = {}
    if retrieval_cache_path:
        cache_path = Path(retrieval_cache_path)
        if cache_path.exists():
            cached = json.loads(cache_path.read_text())
            for i, r in enumerate(cached):
                if r.get("pass_at_10"):
                    cached_chunks_by_idx[i] = r.get("retrieved_chunks", [])
            logger.info(
                "Loaded %d cached retrieval results (pass@10) from %s",
                len(cached_chunks_by_idx), cache_path,
            )
            # Filter items to those that passed retrieval
            items = [item for i, item in enumerate(items) if i in cached_chunks_by_idx]
        else:
            logger.warning("Retrieval cache not found: %s — running full pipeline", cache_path)

    # Filter by retrieval results (cascading mode, index-based)
    if not cached_chunks_by_idx and retrieval_results is not None:
        passed_indices = {i for i, r in enumerate(retrieval_results) if r.pass_at_10}
        items = [item for i, item in enumerate(items) if i in passed_indices]

    if not items:
        logger.warning("No questions passed retrieval gate — skipping generation")
        return [], StageReport(stage="generation", gate_passed=False)

    conc = concurrency or settings.eval_concurrency
    semaphore = asyncio.Semaphore(conc)
    evaluator = MetricEvaluator()

    # Build index map for cached chunks lookup
    all_items_map: dict[int, FinanceBenchItem] = {}
    if cached_chunks_by_idx:
        dataset_path = Path(settings.eval_data_path) / "financebench.json"
        all_dataset = load_dataset(dataset_path)
        all_items_map = {i: item for i, item in enumerate(all_dataset)}

    async def process(item: FinanceBenchItem) -> EvalResult:
        async with semaphore:
            # Find this item's index to look up cached chunks
            item_idx = next(
                (i for i, cached_item in all_items_map.items()
                 if cached_item.question == item.question),
                -1,
            ) if cached_chunks_by_idx else -1

            try:
                if item_idx >= 0 and item_idx in cached_chunks_by_idx:
                    rag_output = await run_rag_pipeline_cached(
                        item, cached_chunks_by_idx[item_idx]
                    )
                else:
                    rag_output = await run_rag_pipeline(item)
            except UsageLimitError:
                raise
            except Exception as exc:
                logger.exception("Pipeline failed for %s", item.question_id)
                return EvalResult(
                    question_id=item.question_id,
                    question=item.question,
                    ground_truth_answer=item.answer,
                    generated_answer="",
                    metrics=MetricScores(errors={"pipeline": repr(exc)}),
                )
            # The judge blocks on a subprocess; keep the event loop free.
            return await asyncio.to_thread(evaluate_single, item, rag_output, evaluator)

    # A usage limit propagates and ends the run. Finished calls are cached, so
    # rerunning the same command picks up where this one stopped.
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(process(item)) for item in items]
    eval_results = [t.result() for t in tasks]

    # Build report
    n = len(eval_results)
    metrics = [r.metrics for r in eval_results]
    verdicts = [m.correctness for m in metrics if m.correctness is not None]
    averages: dict[str, float] = {
        f"{v}_rate": round(verdicts.count(v) / len(verdicts), 4)
        for v in ("correct", "incorrect", "refusal")
        if verdicts
    }
    for name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        avg = _mean(getattr(m, name) for m in metrics)
        if avg is not None:
            averages[f"avg_{name}"] = round(avg, 4)
    averages["errors"] = sum(bool(m.errors) for m in metrics)

    avg_faith = _mean(m.faithfulness for m in metrics) or 0.0
    gate_passed = avg_faith >= GENERATION_GATE_THRESHOLD
    passed_count = sum(
        1 for r in eval_results
        if (r.metrics.faithfulness or 0.0) >= GENERATION_GATE_THRESHOLD
    )

    report = StageReport(
        stage="generation",
        total_questions=n,
        passed=passed_count,
        failed=n - passed_count,
        metric_averages=averages,
        gate_passed=gate_passed,
        gate_threshold=GENERATION_GATE_THRESHOLD,
        gate_value=round(avg_faith, 4),
    )

    return eval_results, report


async def run_rag_pipeline(item: FinanceBenchItem) -> RAGOutput:
    """Run a single question through the RAG pipeline."""
    from qdrant_client import AsyncQdrantClient

    from rag_engine.retrieval.engine import retrieve

    embedder, reranker = _retrieval_models()
    client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)

    try:
        start = time.perf_counter()
        response = await retrieve(
            client=client,
            query=item.question,
            company_name=item.company,
            embedder=embedder,
            reranker=reranker,
            generator=_eval_generator(),
            expander=_eval_expander(),
            selector=_eval_selector(),
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        return RAGOutput(
            question_id=item.question_id,
            question=item.question,
            generated_answer=response.answer,
            retrieved_contexts=[s.text for s in response.sources],
            source_files=[s.metadata.source_file for s in response.sources],
            retrieval_time_ms=elapsed_ms,
        )
    finally:
        await client.close()


async def run_rag_pipeline_cached(
    item: FinanceBenchItem,
    cached_chunks: list[str],
) -> RAGOutput:
    """Generate an answer using cached retrieval chunks (no embed/search/rerank)."""
    from rag_engine.models.schemas import ChunkMetadata, SearchResult

    sources = [
        SearchResult(
            chunk_id=f"cached_{i}",
            text=text,
            score=1.0,
            metadata=ChunkMetadata(
                document_id="cached",
                source_file=item.source_doc,
                company_name=item.company,
                chunk_type="parent",
            ),
        )
        for i, text in enumerate(cached_chunks)
    ]

    generator = _eval_generator()
    start = time.perf_counter()
    answer = await generator.generate(query=item.question, sources=sources)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return RAGOutput(
        question_id=item.question_id,
        question=item.question,
        generated_answer=answer,
        retrieved_contexts=cached_chunks,
        source_files=[item.source_doc] * len(cached_chunks),
        retrieval_time_ms=elapsed_ms,
    )


def evaluate_single(
    item: FinanceBenchItem,
    rag_output: RAGOutput,
    evaluator: MetricEvaluator,
) -> EvalResult:
    """Evaluate a single RAG output against ground truth."""
    metrics = evaluator.evaluate(
        question=item.question,
        answer=rag_output.generated_answer,
        contexts=rag_output.retrieved_contexts,
        ground_truth=item.answer,
    )

    return EvalResult(
        question_id=item.question_id,
        question=item.question,
        ground_truth_answer=item.answer,
        generated_answer=rag_output.generated_answer,
        retrieved_contexts=rag_output.retrieved_contexts,
        metrics=metrics,
        retrieval_time_ms=rag_output.retrieval_time_ms,
    )


# --- Orchestrator ---


async def run_eval(
    dataset_path: str | Path,
    results_dir: str | Path = "",
    max_questions: int = 0,
    stage: str = "all",
    batch_size: int = 5,
    concurrency: int = 0,
    retrieval_cache: str = "",
) -> EvalRunSummary:
    """Run cascading 3-stage evaluation.

    Stages: parsing → retrieval → generation.
    Each stage gates the next — questions that fail a stage are excluded.
    """
    out_dir = Path(results_dir or settings.eval_results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(dataset_path).parent
    pdf_dir = data_dir / "pdfs"

    items = load_dataset(dataset_path)
    if max_questions > 0:
        items = items[:max_questions]

    run_id = uuid.uuid4().hex[:12]
    stage_reports: list[StageReport] = []
    parsing_results: list[ParsingResult] | None = None
    retrieval_results: list[RetrievalResult] | None = None
    eval_results: list[EvalResult] = []

    run_stages = (
        ["parsing", "retrieval", "generation"] if stage == "all" else [stage]
    )

    # --- Stage 1: Parsing ---
    if "parsing" in run_stages:
        if not pdf_dir.exists():
            logger.warning(
                "PDF directory not found at %s. "
                "Run: python -m rag_engine.eval.download --with-pdfs",
                pdf_dir,
            )
        else:
            logger.info("=== Stage 1: Parsing Evaluation ===")
            parsing_results, parsing_report = run_parsing_stage(
                items, pdf_dir, batch_size=batch_size
            )
            stage_reports.append(parsing_report)
            _print_stage_report(parsing_report)

            # Save parsing results
            parsing_path = out_dir / f"{run_id}_parsing.json"
            parsing_path.write_text(json.dumps(
                [r.model_dump() for r in parsing_results], indent=2
            ))
            logger.info("Parsing results saved to %s", parsing_path)

            if not parsing_report.gate_passed and stage == "all":
                logger.warning(
                    "Parsing gate FAILED (%.1f%% < %.1f%%). "
                    "Subsequent stages may produce poor results.",
                    parsing_report.gate_value * 100,
                    parsing_report.gate_threshold * 100,
                )

    # --- Stage 2: Retrieval ---
    if "retrieval" in run_stages:
        logger.info("=== Stage 2: Retrieval Evaluation ===")
        retrieval_results, retrieval_report = await run_retrieval_stage(
            items,
            parsing_results=parsing_results,
            batch_size=batch_size,
        )
        stage_reports.append(retrieval_report)
        _print_stage_report(retrieval_report)

        # Save retrieval results
        retrieval_path = out_dir / f"{run_id}_retrieval.json"
        retrieval_path.write_text(json.dumps(
            [r.model_dump() for r in retrieval_results], indent=2
        ))
        logger.info("Retrieval results saved to %s", retrieval_path)

        if not retrieval_report.gate_passed and stage == "all":
            logger.warning(
                "Retrieval gate FAILED (%.1f%% < %.1f%%). "
                "Generation stage will likely produce poor results.",
                retrieval_report.gate_value * 100,
                retrieval_report.gate_threshold * 100,
            )

    # --- Stage 3: Generation ---
    if "generation" in run_stages:
        logger.info("=== Stage 3: Generation Evaluation ===")
        eval_results, generation_report = await run_generation_stage(
            items,
            retrieval_results=retrieval_results,
            retrieval_cache_path=retrieval_cache,
            concurrency=concurrency,
        )
        stage_reports.append(generation_report)
        _print_stage_report(generation_report)

    # Build summary
    metrics = [r.metrics for r in eval_results]

    summary = EvalRunSummary(
        run_id=run_id,
        timestamp=datetime.now(tz=UTC).isoformat(),
        total_questions=len(items),
        accuracy=_mean(
            float(m.correctness == "correct") for m in metrics if m.correctness is not None
        ),
        avg_faithfulness=_mean(m.faithfulness for m in metrics),
        avg_answer_relevancy=_mean(m.answer_relevancy for m in metrics),
        avg_context_precision=_mean(m.context_precision for m in metrics),
        avg_context_recall=_mean(m.context_recall for m in metrics),
        results=eval_results,
        stage_reports=stage_reports,
        config={
            "dataset": str(dataset_path),
            "max_questions": max_questions,
            "stage": stage,
            "batch_size": batch_size,
            "eval_model": settings.eval_model,
            "llm_model": settings.llm_model,
            "query_expansion_enabled": settings.query_expansion_enabled,
            "expand_radius": settings.expand_radius,
            "rrf_dense_weight": settings.rrf_dense_weight,
            "collection_name": settings.collection_name,
            "embedding_model": settings.embedding_model,
            "retrieval_top_k": settings.retrieval_top_k,
            "rerank_top_n": settings.rerank_top_n,
            "rerank_model": settings.rerank_model if settings.rerank_enabled else None,
        },
    )

    result_path = out_dir / f"{run_id}_summary.json"
    result_path.write_text(summary.model_dump_json(indent=2))
    logger.info("Summary saved to %s", result_path)

    return summary


def _print_stage_report(report: StageReport) -> None:
    """Print a formatted stage report to the log."""
    logger.info("--- %s Stage Report ---", report.stage.upper())
    logger.info("  Total: %d | Passed: %d | Failed: %d", report.total_questions, report.passed, report.failed)
    for metric, value in report.metric_averages.items():
        logger.info("  %s: %.4f", metric, value)
    if report.gate_threshold > 0:
        status = "PASSED" if report.gate_passed else "FAILED"
        logger.info(
            "  Gate: %s (%.4f vs threshold %.4f)",
            status, report.gate_value, report.gate_threshold,
        )


def main() -> None:
    """CLI entrypoint for running evaluations."""
    parser = argparse.ArgumentParser(description="Run cascading 3-stage RAG evaluation")
    parser.add_argument(
        "--stage",
        choices=["parsing", "retrieval", "generation", "all"],
        default="all",
        help="Which stage(s) to run (default: all)",
    )
    parser.add_argument(
        "--max-questions", type=int, default=0,
        help="Limit to first N questions (0 = all)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=5,
        help="Batch size for PDF processing (default: 5)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=0,
        help="Max concurrent generation evaluations (0 = use config default)",
    )
    parser.add_argument(
        "--results-dir", type=str, default="",
        help="Directory to save results (default: from config)",
    )
    parser.add_argument(
        "--retrieval-cache", type=str, default="",
        help="Path to cached retrieval results JSON (skips embed/search/rerank)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    data_dir = Path(settings.eval_data_path)
    dataset_path = data_dir / "financebench.json"

    if not dataset_path.exists():
        logger.error(
            "Dataset file not found: %s\nRun: python -m rag_engine.eval.download",
            dataset_path,
        )
        return

    try:
        asyncio.run(run_eval(
            dataset_path=dataset_path,
            results_dir=args.results_dir,
            max_questions=args.max_questions,
            stage=args.stage,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
            retrieval_cache=args.retrieval_cache,
        ))
    except* UsageLimitError as group:
        logger.error(
            "Claude usage limit reached: %s\nFinished calls are cached. Rerun the "
            "same command after the limit resets to continue.",
            group.exceptions[0],
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
