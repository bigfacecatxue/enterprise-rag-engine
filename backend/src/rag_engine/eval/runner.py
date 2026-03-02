"""Evaluation runner: load dataset, run RAG pipeline, compute metrics, save results."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from rag_engine.config import settings
from rag_engine.eval.metrics import MetricEvaluator
from rag_engine.eval.models import (
    EvalResult,
    EvalRunSummary,
    FinanceBenchItem,
    RAGOutput,
)

logger = logging.getLogger(__name__)


def load_dataset(path: str | Path) -> list[FinanceBenchItem]:
    """Load a FinanceBench JSON file (dev or test split)."""
    data = json.loads(Path(path).read_text())
    return [FinanceBenchItem(**item) for item in data]


async def run_rag_pipeline(item: FinanceBenchItem) -> RAGOutput:
    """Run a single question through the RAG pipeline.

    Requires a running Qdrant instance with ingested data.
    """
    from qdrant_client import AsyncQdrantClient

    from rag_engine.ingestion.embedder import Embedder
    from rag_engine.llm.generator import AnswerGenerator
    from rag_engine.retrieval.engine import retrieve
    from rag_engine.retrieval.reranker import Reranker

    client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)

    try:
        start = time.perf_counter()
        response = await retrieve(
            client=client,
            query=item.question,
            embedder=Embedder(),
            reranker=Reranker(),
            generator=AnswerGenerator(),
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


async def run_eval(
    dataset_path: str | Path,
    results_dir: str | Path = "",
    max_questions: int = 0,
    concurrency: int = 0,
) -> EvalRunSummary:
    """Run full evaluation: load data → RAG pipeline → metrics → save results."""
    out_dir = Path(results_dir or settings.eval_results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    conc = concurrency or settings.eval_concurrency
    semaphore = asyncio.Semaphore(conc)
    evaluator = MetricEvaluator()

    items = load_dataset(dataset_path)
    if max_questions > 0:
        items = items[:max_questions]

    logger.info("Running eval on %d questions (concurrency=%d)", len(items), conc)

    async def process(item: FinanceBenchItem) -> EvalResult:
        async with semaphore:
            rag_output = await run_rag_pipeline(item)
            return evaluate_single(item, rag_output, evaluator)

    tasks = [process(item) for item in items]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    eval_results: list[EvalResult] = []
    for r in results:
        if isinstance(r, EvalResult):
            eval_results.append(r)
        else:
            logger.error("Eval task failed: %s", r)

    # Compute averages
    n = len(eval_results)
    avg_faith = sum(r.metrics.faithfulness for r in eval_results) / n if n else 0.0
    avg_rel = sum(r.metrics.answer_relevancy for r in eval_results) / n if n else 0.0
    avg_prec = sum(r.metrics.context_precision for r in eval_results) / n if n else 0.0
    avg_rec = sum(r.metrics.context_recall for r in eval_results) / n if n else 0.0

    run_id = uuid.uuid4().hex[:12]
    summary = EvalRunSummary(
        run_id=run_id,
        timestamp=datetime.now(tz=UTC).isoformat(),
        total_questions=n,
        avg_faithfulness=avg_faith,
        avg_answer_relevancy=avg_rel,
        avg_context_precision=avg_prec,
        avg_context_recall=avg_rec,
        results=eval_results,
        config={
            "dataset": str(dataset_path),
            "max_questions": max_questions,
            "concurrency": conc,
            "eval_model": settings.eval_model,
        },
    )

    result_path = out_dir / f"{run_id}.json"
    result_path.write_text(summary.model_dump_json(indent=2))
    logger.info("Results saved to %s", result_path)
    logger.info(
        "Averages — faithfulness: %.3f, relevancy: %.3f, precision: %.3f, recall: %.3f",
        avg_faith, avg_rel, avg_prec, avg_rec,
    )

    return summary


def main() -> None:
    """CLI entrypoint for running evaluations."""
    parser = argparse.ArgumentParser(description="Run RAG evaluation")
    parser.add_argument(
        "--split", choices=["dev", "test"], default="dev",
        help="Which dataset split to evaluate (default: dev)",
    )
    parser.add_argument(
        "--max-questions", type=int, default=0,
        help="Limit to first N questions (0 = all)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=0,
        help="Max concurrent evaluations (0 = use config default)",
    )
    parser.add_argument(
        "--results-dir", type=str, default="",
        help="Directory to save results (default: from config)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    data_dir = Path(settings.eval_data_path)
    dataset_path = data_dir / f"financebench_{args.split}.json"

    if not dataset_path.exists():
        logger.error(
            "Dataset file not found: %s\nRun: python -m rag_engine.eval.download",
            dataset_path,
        )
        return

    asyncio.run(run_eval(
        dataset_path=dataset_path,
        results_dir=args.results_dir,
        max_questions=args.max_questions,
        concurrency=args.concurrency,
    ))


if __name__ == "__main__":
    main()
