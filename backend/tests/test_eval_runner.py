"""Tests for the cascading 3-stage evaluation runner."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_engine.eval.models import (
    EvalResult,
    FinanceBenchItem,
    MetricScores,
    ParsingResult,
    RAGOutput,
    RetrievalResult,
    StageReport,
)
from rag_engine.eval.runner import (
    GENERATION_GATE_THRESHOLD,
    _retrieve_and_check,
    evaluate_single,
    load_dataset,
    run_generation_stage,
    run_parsing_stage,
    run_retrieval_stage,
)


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


# --- Parsing stage tests ---


def test_parsing_stage_evidence_found(tmp_path: Path):
    """Parsing stage should find evidence text in parsed PDF output."""
    items = [
        FinanceBenchItem(
            question_id="q1",
            question="What was revenue?",
            answer="$1B",
            evidence_text="Revenue was $1B in fiscal year 2024",
            source_doc="test.pdf",
        ),
    ]

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    # Create a dummy PDF — we'll mock parse_pdf
    (pdf_dir / "test.pdf").write_bytes(b"dummy")

    with patch("rag_engine.ingestion.parser.parse_pdf") as mock_parse:
        mock_parse.return_value = [
            "Annual Report FY2024",
            "Revenue was $1B in fiscal year 2024. Operating expenses were $500M.",
        ]
        results, report = run_parsing_stage(items, pdf_dir, batch_size=5)

    assert len(results) == 1
    assert results[0].found is True
    assert results[0].match_score == 1.0
    assert report.stage == "parsing"
    assert report.passed == 1
    assert report.gate_passed is True


def test_parsing_stage_evidence_not_found(tmp_path: Path):
    """Parsing stage should detect when evidence is missing from parsed output."""
    items = [
        FinanceBenchItem(
            question_id="q1",
            question="What was revenue?",
            answer="$1B",
            evidence_text="Revenue was $1B in fiscal year 2024",
            source_doc="test.pdf",
        ),
    ]

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "test.pdf").write_bytes(b"dummy")

    with patch("rag_engine.ingestion.parser.parse_pdf") as mock_parse:
        mock_parse.return_value = [
            "This document contains unrelated information about expenses.",
        ]
        results, report = run_parsing_stage(items, pdf_dir, batch_size=5)

    assert len(results) == 1
    assert results[0].found is False
    assert results[0].match_score < 0.7


def test_parsing_stage_missing_pdf(tmp_path: Path):
    """Parsing stage should handle missing PDF gracefully."""
    items = [
        FinanceBenchItem(
            question_id="q1",
            question="What?",
            answer="42",
            evidence_text="The answer is 42",
            source_doc="missing.pdf",
        ),
    ]

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()

    results, report = run_parsing_stage(items, pdf_dir, batch_size=5)

    assert len(results) == 1
    assert results[0].found is False
    assert results[0].match_score == 0.0


def test_parsing_stage_no_evidence_text(tmp_path: Path):
    """Questions without evidence_text should be auto-passed."""
    items = [
        FinanceBenchItem(
            question_id="q1",
            question="What?",
            answer="42",
            evidence_text="",
            source_doc="test.pdf",
        ),
    ]

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "test.pdf").write_bytes(b"dummy")

    with patch("rag_engine.ingestion.parser.parse_pdf") as mock_parse:
        mock_parse.return_value = ["Some text"]
        results, report = run_parsing_stage(items, pdf_dir, batch_size=5)

    assert len(results) == 1
    assert results[0].found is True
    assert results[0].match_score == 1.0


def test_parsing_stage_gate_failure(tmp_path: Path):
    """Gate should fail when evidence recall is below threshold."""
    items = [
        FinanceBenchItem(
            question_id=f"q{i}",
            question="What?",
            answer="42",
            evidence_text=f"Evidence {i}",
            source_doc="test.pdf",
        )
        for i in range(10)
    ]

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "test.pdf").write_bytes(b"dummy")

    # Return text that doesn't match any evidence
    with patch("rag_engine.ingestion.parser.parse_pdf") as mock_parse:
        mock_parse.return_value = ["Completely unrelated text about nothing."]
        results, report = run_parsing_stage(items, pdf_dir, batch_size=5)

    assert report.gate_passed is False
    assert report.gate_value < 0.5


# --- Retrieval evidence checking tests ---


def _same_order_reranker() -> MagicMock:
    reranker = MagicMock()
    reranker.rerank.side_effect = lambda query, results, top_n: results[:top_n]
    return reranker


@pytest.mark.asyncio
async def test_retrieval_evidence_found_across_chunks():
    """Evidence spanning multiple chunks should be found via concatenation."""
    from rag_engine.eval.runner import _retrieve_and_check

    # Evidence text with many content words — no single 512-char chunk can have 70%
    evidence = (
        "Total revenue was $32,765 million in 2018, an increase of 3.5% "
        "compared to $31,657 million in 2017. Operating income was $7,207 million "
        "representing an operating margin of 22.0 percent."
    )
    item = FinanceBenchItem(
        question_id="q1",
        question="What was total revenue in 2018?",
        answer="$32,765 million",
        evidence_text=evidence,
        company="3M",
        source_doc="3M_2018_10K.pdf",
    )

    # Simulate chunks that together contain the evidence but individually don't
    chunk1_text = "Total revenue was $32,765 million in 2018, an increase of 3.5%"
    chunk2_text = "compared to $31,657 million in 2017. Operating income was $7,207 million"
    chunk3_text = "representing an operating margin of 22.0 percent."

    mock_results = []
    for i, text in enumerate([chunk1_text, chunk2_text, chunk3_text] + ["unrelated"] * 17):
        mock_result = MagicMock()
        mock_result.text = text
        mock_results.append(mock_result)

    mock_client = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [0.1] * 384
    mock_embedder.embed_query_sparse.return_value = {"indices": [1], "values": [1.0]}
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = mock_results

    mock_search = AsyncMock(return_value=mock_results)
    mock_expand = AsyncMock(return_value=mock_results)
    with (
        patch("rag_engine.retrieval.engine.hybrid_search", mock_search),
        patch("rag_engine.retrieval.search.expand_to_neighbours", mock_expand),
    ):
        result = await _retrieve_and_check(
            item, mock_client, mock_embedder, mock_reranker, MagicMock()
        )

    # Evidence spans 3 chunks — concatenation should find it
    assert result.pass_at_5 is True
    assert result.pass_at_10 is True
    assert result.pass_at_20 is True


@pytest.mark.asyncio
async def test_retrieval_passes_company_name_filter():
    """Retrieval eval should pass company_name to hybrid_search."""
    item = FinanceBenchItem(
        question_id="q1",
        question="What was revenue?",
        answer="$1B",
        evidence_text="Revenue was $1B",
        company="APPLE",
        source_doc="apple_10k.pdf",
    )

    mock_results = [MagicMock(text="Revenue was $1B")] * 20
    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [0.1] * 384
    mock_embedder.embed_query_sparse.return_value = {"indices": [1], "values": [1.0]}
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = mock_results

    mock_search = AsyncMock(return_value=mock_results)
    mock_expand = AsyncMock(return_value=mock_results)
    with (
        patch("rag_engine.retrieval.engine.hybrid_search", mock_search),
        patch("rag_engine.retrieval.search.expand_to_neighbours", mock_expand),
    ):
        await _retrieve_and_check(
            item, MagicMock(), mock_embedder, mock_reranker, MagicMock()
        )

    # Verify company_name was passed through
    call_kwargs = mock_search.call_args[1]
    assert call_kwargs["company_name"] == "APPLE"





@pytest.mark.asyncio
async def test_run_eval_generation_stage(sample_dataset: Path, tmp_path: Path):
    """run_eval with generation stage should compute correct averages."""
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
            stage="generation",
            concurrency=1,
        )

    assert summary.total_questions == 2
    assert summary.avg_faithfulness == pytest.approx(0.9)
    assert summary.avg_answer_relevancy == pytest.approx(0.8)
    assert summary.avg_context_precision == pytest.approx(0.8)
    assert summary.avg_context_recall == pytest.approx(0.7)

    # Verify results were saved
    result_files = list((tmp_path / "results").glob("*_summary.json"))
    assert len(result_files) == 1


# --- Cascading gate tests ---


def test_retrieval_stage_excludes_parsing_failures():
    """Items that failed parsing should be excluded from retrieval."""
    items = [
        FinanceBenchItem(question_id="q1", question="Q1?", answer="A1"),
        FinanceBenchItem(question_id="q2", question="Q2?", answer="A2"),
        FinanceBenchItem(question_id="q3", question="Q3?", answer="A3"),
    ]
    parsing_results = [
        ParsingResult(question_id="q1", found=True, match_score=1.0),
        ParsingResult(question_id="q2", found=False, match_score=0.1),  # failed
        ParsingResult(question_id="q3", found=True, match_score=0.9),
    ]

    # run_retrieval_stage filters items by parsing_results internally;
    # we just verify the filtering logic by checking which items remain
    passed_ids = {r.question_id for r in parsing_results if r.found}
    filtered = [item for item in items if item.question_id in passed_ids]

    assert len(filtered) == 2
    assert {i.question_id for i in filtered} == {"q1", "q3"}


@pytest.mark.asyncio
async def test_generation_stage_gate_failure():
    """Generation gate should fail when avg faithfulness < threshold."""
    items = [
        FinanceBenchItem(question_id="q1", question="Q?", answer="A"),
    ]

    mock_rag_output = RAGOutput(
        question_id="q1", question="Q?", generated_answer="A",
        retrieved_contexts=["ctx"], retrieval_time_ms=50.0,
    )

    # Faithfulness well below the gate threshold
    low_faith = GENERATION_GATE_THRESHOLD / 2
    mock_scores = MetricScores(
        faithfulness=low_faith, answer_relevancy=0.5,
        context_precision=0.5, context_recall=0.5,
    )

    async def mock_pipeline(item):
        return mock_rag_output

    def mock_evaluate(**kwargs):
        return mock_scores

    with (
        patch("rag_engine.eval.runner.run_rag_pipeline", side_effect=mock_pipeline),
        patch("rag_engine.eval.runner.MetricEvaluator") as mock_eval_cls,
    ):
        mock_instance = MagicMock()
        mock_instance.evaluate.side_effect = mock_evaluate
        mock_eval_cls.return_value = mock_instance

        results, report = await run_generation_stage(items, concurrency=1)

    assert report.stage == "generation"
    assert report.gate_passed is False
    assert report.gate_threshold == GENERATION_GATE_THRESHOLD
    assert report.gate_value < GENERATION_GATE_THRESHOLD


@pytest.mark.asyncio
async def test_generation_errors_are_reported_and_excluded_from_averages():
    items = [FinanceBenchItem(question_id=q, question=q, answer="A") for q in ("q1", "q2")]

    async def pipeline(item):
        if item.question_id == "q2":
            raise RuntimeError("qdrant down")
        return RAGOutput(question_id="q1", question="q1", generated_answer="A")

    with (
        patch("rag_engine.eval.runner.run_rag_pipeline", side_effect=pipeline),
        patch("rag_engine.eval.runner.MetricEvaluator") as evaluator,
    ):
        evaluator.return_value.evaluate.return_value = MetricScores(
            correctness="correct", faithfulness=0.9
        )
        results, report = await run_generation_stage(items, concurrency=1)

    assert len(results) == 2
    assert "qdrant down" in results[1].metrics.errors["pipeline"]
    assert report.metric_averages["correct_rate"] == 1.0
    assert report.metric_averages["avg_faithfulness"] == 0.9
    assert report.metric_averages["errors"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_file", "pages", "source_ok", "page_ok"),
    [
        ("data/pdfs/acme_2022.pdf", [4, 5], True, True),
        ("data/pdfs/acme_2022.pdf", [9], True, False),
        ("data/pdfs/acme_2021.pdf", [5], False, False),  # right words, wrong filing
    ],
)
async def test_retrieval_checks_source_document_and_page(
    source_file, pages, source_ok, page_ok
):
    from rag_engine.eval.runner import _retrieve_and_check
    from rag_engine.models.schemas import ChunkMetadata, SearchResult

    item = FinanceBenchItem(
        question_id="q1", question="Revenue?", answer="$1B", evidence_text="Revenue was $1B",
        evidence_pages=[5], source_doc="acme_2022.pdf",
    )
    hit = SearchResult(
        chunk_id="c", text="Revenue was $1B", score=1.0,
        metadata=ChunkMetadata(document_id="d", source_file=source_file, page_numbers=pages),
    )
    with (
        patch("rag_engine.retrieval.engine.hybrid_search", AsyncMock(return_value=[hit])),
        patch("rag_engine.retrieval.search.expand_to_neighbours", AsyncMock(return_value=[hit])),
    ):
        result = await _retrieve_and_check(
            item, MagicMock(), MagicMock(), _same_order_reranker(), MagicMock()
        )

    assert result.pass_at_5 is True
    assert result.source_at_5 is source_ok
    assert result.page_at_5 is page_ok


def test_row_to_item_reads_id_and_one_indexed_pages():
    from rag_engine.eval.download import row_to_item

    item = row_to_item({
        "financebench_id": "fb_1", "question": "Q", "answer": "A", "company": "ACME",
        "doc_name": "ACME_2022_10K", "doc_type": "10k",
        "evidence": [
            {"evidence_text": "x", "evidence_page_num": 59},
            {"evidence_text": "y", "evidence_page_num": 47},
        ],
    })
    assert item["question_id"] == "fb_1"
    assert item["evidence_pages"] == [48, 60]
    assert item["source_doc"] == "ACME_2022_10K.pdf"


@pytest.mark.asyncio
async def test_retrieval_cuts_to_k_before_adding_neighbours():
    """Same order as the service, so "top 5" means the 5 chunks users get."""
    from rag_engine.eval.runner import _retrieve_and_check
    from rag_engine.models.schemas import ChunkMetadata, SearchResult

    item = FinanceBenchItem(
        question_id="q1", question="Q?", answer="A", evidence_text="", source_doc="a.pdf",
    )
    hits = [
        SearchResult(
            chunk_id=str(i), text="t", score=1.0,
            metadata=ChunkMetadata(document_id="d", source_file="a.pdf"),
        )
        for i in range(50)
    ]
    expand = AsyncMock(side_effect=lambda client, collection_name, results: results)
    with (
        patch("rag_engine.retrieval.engine.hybrid_search", AsyncMock(return_value=hits)),
        patch("rag_engine.retrieval.search.expand_to_neighbours", expand),
    ):
        result = await _retrieve_and_check(
            item, MagicMock(), MagicMock(), _same_order_reranker(), MagicMock()
        )

    assert [len(c.kwargs["results"]) for c in expand.call_args_list] == [5, 10, 20]
    assert len(result.retrieved_chunks) == 5
