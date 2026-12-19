"""Data models for the evaluation framework."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FinanceBenchItem(BaseModel):
    """A single question-answer pair from the FinanceBench dataset."""

    question_id: str
    question: str
    answer: str
    evidence_text: str = ""
    evidence_pages: list[int] = Field(default_factory=list)  # 1-indexed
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
    """Judge scores for one answer.

    None means "not scored", never "scored zero": either the metric does not
    apply (a refusal makes no claims) or the judge failed, in which case
    `errors` says why.
    """

    correctness: Literal["correct", "incorrect", "refusal"] | None = None
    correctness_reason: str = ""
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    errors: dict[str, str] = Field(default_factory=dict)


# --- Stage-level models ---


class ParsingResult(BaseModel):
    """Result of checking whether evidence text was found in parsed PDF output."""

    question_id: str
    evidence_text: str = ""
    found: bool = False
    match_score: float = 0.0
    parsed_text_snippet: str = ""


class RetrievalResult(BaseModel):
    """Result of checking whether retrieval found the right chunks.

    pass_at_k:   evidence words appear in the top k, from any document
    source_at_k: same check, counting only chunks from the evidence's document
    page_at_k:   a top-k chunk covers a page the evidence is on
    """

    question_id: str
    pass_at_5: bool = False
    pass_at_10: bool = False
    pass_at_20: bool = False
    source_at_5: bool = False
    source_at_10: bool = False
    source_at_20: bool = False
    page_at_5: bool = False
    page_at_10: bool = False
    page_at_20: bool = False
    error: str = ""  # set when retrieval itself failed; excluded from rates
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
    accuracy: float | None = None
    avg_faithfulness: float | None = None
    avg_answer_relevancy: float | None = None
    avg_context_precision: float | None = None
    avg_context_recall: float | None = None
    results: list[EvalResult] = Field(default_factory=list)
    stage_reports: list[StageReport] = Field(default_factory=list)
    config: dict = Field(default_factory=dict)
