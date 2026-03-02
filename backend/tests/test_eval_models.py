"""Tests for evaluation data models."""

from rag_engine.eval.models import (
    EvalResult,
    EvalRunSummary,
    FinanceBenchItem,
    MetricScores,
    RAGOutput,
)


def test_financebench_item_minimal():
    item = FinanceBenchItem(question_id="q1", question="What?", answer="42")
    assert item.question_id == "q1"
    assert item.evidence_text == ""


def test_financebench_item_full():
    item = FinanceBenchItem(
        question_id="q1",
        question="What was revenue?",
        answer="$1B",
        evidence_text="Revenue was $1B in FY2024.",
        company="ACME",
        source_doc="10k.pdf",
        doc_type="10-K",
    )
    assert item.company == "ACME"
    assert item.doc_type == "10-K"


def test_rag_output():
    output = RAGOutput(
        question_id="q1",
        question="What?",
        generated_answer="42",
        retrieved_contexts=["ctx1", "ctx2"],
        source_files=["doc.pdf"],
        retrieval_time_ms=150.5,
    )
    assert len(output.retrieved_contexts) == 2
    assert output.retrieval_time_ms == 150.5


def test_metric_scores_defaults():
    scores = MetricScores()
    assert scores.faithfulness == 0.0
    assert scores.answer_relevancy == 0.0
    assert scores.context_precision == 0.0
    assert scores.context_recall == 0.0


def test_metric_scores_values():
    scores = MetricScores(
        faithfulness=0.8, answer_relevancy=0.9,
        context_precision=0.7, context_recall=0.6,
    )
    assert scores.faithfulness == 0.8


def test_eval_result():
    result = EvalResult(
        question_id="q1",
        question="What?",
        ground_truth_answer="42",
        generated_answer="Forty-two",
        retrieved_contexts=["ctx"],
        metrics=MetricScores(faithfulness=1.0),
    )
    assert result.metrics.faithfulness == 1.0
    assert result.generated_answer == "Forty-two"


def test_eval_run_summary():
    summary = EvalRunSummary(
        run_id="abc123",
        timestamp="2024-01-01T00:00:00Z",
        total_questions=2,
        avg_faithfulness=0.85,
        avg_answer_relevancy=0.9,
        avg_context_precision=0.75,
        avg_context_recall=0.8,
    )
    assert summary.total_questions == 2
    assert summary.avg_faithfulness == 0.85


def test_eval_run_summary_serialization():
    summary = EvalRunSummary(
        run_id="abc", timestamp="2024-01-01T00:00:00Z", total_questions=0,
    )
    data = summary.model_dump()
    assert data["run_id"] == "abc"
    assert data["results"] == []
