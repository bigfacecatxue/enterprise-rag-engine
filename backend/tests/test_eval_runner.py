"""Tests for the evaluation runner."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from rag_engine.eval.models import (
    EvalResult,
    FinanceBenchItem,
    MetricScores,
    RAGOutput,
)
from rag_engine.eval.runner import evaluate_single, load_dataset


@pytest.fixture
def sample_dataset(tmp_path: Path) -> Path:
    """Create a small dataset file for testing."""
    items = [
        {
            "question_id": "q1",
            "question": "What was revenue?",
            "answer": "$1B",
            "evidence_text": "Revenue was $1B.",
            "company": "ACME",
            "source_doc": "10k.pdf",
            "doc_type": "10-K",
        },
        {
            "question_id": "q2",
            "question": "What was net income?",
            "answer": "$200M",
            "evidence_text": "Net income was $200M.",
            "company": "ACME",
            "source_doc": "10k.pdf",
            "doc_type": "10-K",
        },
    ]
    path = tmp_path / "test_data.json"
    path.write_text(json.dumps(items))
    return path


def test_load_dataset(sample_dataset: Path):
    items = load_dataset(sample_dataset)
    assert len(items) == 2
    assert isinstance(items[0], FinanceBenchItem)
    assert items[0].question_id == "q1"
    assert items[1].question == "What was net income?"


def test_evaluate_single_computes_metrics():
    """evaluate_single should call evaluator and return EvalResult."""
    item = FinanceBenchItem(
        question_id="q1", question="What was revenue?", answer="$1B",
    )
    rag_output = RAGOutput(
        question_id="q1",
        question="What was revenue?",
        generated_answer="Revenue was $1 billion.",
        retrieved_contexts=["Revenue reached $1B in FY2024."],
        retrieval_time_ms=100.0,
    )

    mock_evaluator = MagicMock()
    mock_evaluator.evaluate.return_value = MetricScores(
        faithfulness=0.9, answer_relevancy=0.8,
        context_precision=0.7, context_recall=0.6,
    )

    result = evaluate_single(item, rag_output, mock_evaluator)

    assert isinstance(result, EvalResult)
    assert result.question_id == "q1"
    assert result.metrics.faithfulness == 0.9
    assert result.metrics.answer_relevancy == 0.8
    assert result.generated_answer == "Revenue was $1 billion."
    assert result.ground_truth_answer == "$1B"
    mock_evaluator.evaluate.assert_called_once()


@pytest.mark.asyncio
async def test_run_eval_summary_averages(sample_dataset: Path, tmp_path: Path):
    """run_eval should compute correct averages across results."""
    from rag_engine.eval.runner import run_eval

    mock_rag_output_1 = RAGOutput(
        question_id="q1", question="Q1?", generated_answer="A1",
        retrieved_contexts=["ctx1"], retrieval_time_ms=50.0,
    )
    mock_rag_output_2 = RAGOutput(
        question_id="q2", question="Q2?", generated_answer="A2",
        retrieved_contexts=["ctx2"], retrieval_time_ms=75.0,
    )
    rag_outputs = iter([mock_rag_output_1, mock_rag_output_2])

    mock_scores_1 = MetricScores(
        faithfulness=0.8, answer_relevancy=0.9,
        context_precision=0.7, context_recall=0.6,
    )
    mock_scores_2 = MetricScores(
        faithfulness=1.0, answer_relevancy=0.7,
        context_precision=0.9, context_recall=0.8,
    )
    scores = iter([mock_scores_1, mock_scores_2])

    async def mock_pipeline(item):
        return next(rag_outputs)

    def mock_evaluate(**kwargs):
        return next(scores)

    with (
        patch("rag_engine.eval.runner.run_rag_pipeline", side_effect=mock_pipeline),
        patch("rag_engine.eval.runner.MetricEvaluator") as mock_eval_cls,
    ):
        mock_instance = MagicMock()
        mock_instance.evaluate.side_effect = mock_evaluate
        mock_eval_cls.return_value = mock_instance

        summary = await run_eval(
            dataset_path=sample_dataset,
            results_dir=tmp_path / "results",
            max_questions=2,
            concurrency=1,
        )

    assert summary.total_questions == 2
    assert summary.avg_faithfulness == pytest.approx(0.9)
    assert summary.avg_answer_relevancy == pytest.approx(0.8)
    assert summary.avg_context_precision == pytest.approx(0.8)
    assert summary.avg_context_recall == pytest.approx(0.7)

    # Verify results were saved
    result_file = tmp_path / "results" / f"{summary.run_id}.json"
    assert result_file.exists()
