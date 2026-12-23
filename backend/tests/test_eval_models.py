"""Tests for evaluation data models."""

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
    assert scores.correctness is None
    assert scores.faithfulness is None
    assert scores.answer_relevancy is None
    assert scores.context_precision is None
    assert scores.context_recall is None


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
    assert data["stage_reports"] == []


# --- New stage-level model tests ---


def test_parsing_result():
    result = ParsingResult(
        question_id="q1",
        evidence_text="Revenue was $1B.",
        found=True,
        match_score=0.95,
        parsed_text_snippet="...Revenue was $1B in the fiscal year...",
    )
    assert result.found is True
    assert result.match_score == 0.95


def test_parsing_result_defaults():
    result = ParsingResult(question_id="q1")
    assert result.found is False
    assert result.match_score == 0.0
    assert result.evidence_text == ""


def test_retrieval_result():
    result = RetrievalResult(
        question_id="q1",
        pass_at_5=True,
        pass_at_10=True,
        pass_at_20=True,
        retrieved_chunks=["chunk1", "chunk2"],
    )
    assert result.pass_at_5 is True
    assert len(result.retrieved_chunks) == 2


def test_retrieval_result_defaults():
    result = RetrievalResult(question_id="q1")
    assert result.pass_at_5 is False
    assert result.pass_at_10 is False
    assert result.pass_at_20 is False
    assert result.retrieved_chunks == []


def test_stage_report():
    report = StageReport(
        stage="parsing",
        total_questions=10,
        passed=8,
        failed=2,
        metric_averages={"evidence_recall": 0.8},
        gate_passed=True,
        gate_threshold=0.5,
        gate_value=0.8,
    )
    assert report.stage == "parsing"
    assert report.gate_passed is True
    assert report.metric_averages["evidence_recall"] == 0.8


def test_stage_report_defaults():
    report = StageReport(stage="retrieval")
    assert report.total_questions == 0
    assert report.gate_passed is True
    assert report.metric_averages == {}


def test_eval_run_summary_with_stage_reports():
    report = StageReport(stage="parsing", total_questions=5, passed=4, failed=1)
    summary = EvalRunSummary(
        run_id="abc",
        timestamp="2024-01-01T00:00:00Z",
        total_questions=5,
        stage_reports=[report],
    )
    assert len(summary.stage_reports) == 1
    assert summary.stage_reports[0].stage == "parsing"
