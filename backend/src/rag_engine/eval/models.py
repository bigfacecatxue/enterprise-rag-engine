"""Data models for the evaluation framework."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FinanceBenchItem(BaseModel):
    """A single question-answer pair from the FinanceBench dataset."""

    question_id: str
    question: str
    answer: str
    evidence_text: str = ""
    company: str = ""
    source_doc: str = ""
    doc_type: str = ""


class RAGOutput(BaseModel):
    """Output from running a single question through the RAG pipeline."""

    question_id: str
    question: str
    generated_answer: str
    retrieved_contexts: list[str] = Field(default_factory=list)
    source_files: list[str] = Field(default_factory=list)
    retrieval_time_ms: float = 0.0


class MetricScores(BaseModel):
    """Scores for the four RAGAS-style metrics (0.0 - 1.0)."""

    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0


# --- Stage-level models ---


class ParsingResult(BaseModel):
    """Result of checking whether evidence text was found in parsed PDF output."""

    question_id: str
    evidence_text: str = ""
    found: bool = False
    match_score: float = 0.0
    parsed_text_snippet: str = ""


class RetrievalResult(BaseModel):
    """Result of checking whether retrieval found the right chunks."""

    question_id: str
    pass_at_5: bool = False
    pass_at_10: bool = False
    pass_at_20: bool = False
    retrieved_chunks: list[str] = Field(default_factory=list)


class StageReport(BaseModel):
    """Summary report for a single evaluation stage."""

    stage: str
    total_questions: int = 0
    passed: int = 0
    failed: int = 0
    metric_averages: dict[str, float] = Field(default_factory=dict)
    gate_passed: bool = True
    gate_threshold: float = 0.0
    gate_value: float = 0.0


class EvalResult(BaseModel):
    """Full evaluation result for a single question."""

    question_id: str
    question: str
    ground_truth_answer: str
    generated_answer: str
    retrieved_contexts: list[str] = Field(default_factory=list)
    metrics: MetricScores = Field(default_factory=MetricScores)
    retrieval_time_ms: float = 0.0


class EvalRunSummary(BaseModel):
    """Summary of a complete evaluation run."""

    run_id: str
    timestamp: str
    total_questions: int
    avg_faithfulness: float = 0.0
    avg_answer_relevancy: float = 0.0
    avg_context_precision: float = 0.0
    avg_context_recall: float = 0.0
    results: list[EvalResult] = Field(default_factory=list)
    stage_reports: list[StageReport] = Field(default_factory=list)
    config: dict = Field(default_factory=dict)
