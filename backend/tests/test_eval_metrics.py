"""Tests for RAGAS-style evaluation metrics."""

import json
from unittest.mock import MagicMock

from rag_engine.eval.metrics import (
    MetricEvaluator,
    _cosine_similarity,
    _parse_float,
    _parse_json_list,
)


def _mock_evaluator(responses: list[str]) -> MetricEvaluator:
    """Create evaluator with mock client returning predetermined responses."""
    mock_client = MagicMock()
    call_count = {"i": 0}

    def _create(**kwargs):
        idx = call_count["i"]
        call_count["i"] += 1
        mock_resp = MagicMock()
        mock_resp.content = [MagicMock(text=responses[idx % len(responses)])]
        return mock_resp

    mock_client.messages.create.side_effect = _create
    return MetricEvaluator(client=mock_client, api_key="sk-test")


# --- Helper tests ---


def test_parse_json_list_valid():
    assert _parse_json_list('["a", "b"]') == ["a", "b"]


def test_parse_json_list_with_code_fence():
    assert _parse_json_list('```json\n["a"]\n```') == ["a"]


def test_parse_json_list_invalid():
    assert _parse_json_list("not json") == []


def test_parse_float_valid():
    assert _parse_float("0.85") == 0.85


def test_parse_float_with_text():
    assert _parse_float("The score is 0.7 out of 1.0") == 0.7


def test_parse_float_clamped():
    assert _parse_float("1.5") == 1.0


def test_parse_float_invalid():
    assert _parse_float("no number") == 0.0


def test_cosine_similarity_identical():
    assert _cosine_similarity([1, 0], [1, 0]) == 1.0


def test_cosine_similarity_orthogonal():
    assert _cosine_similarity([1, 0], [0, 1]) == 0.0


def test_cosine_similarity_zero_vector():
    assert _cosine_similarity([0, 0], [1, 1]) == 0.0


# --- Faithfulness ---


def test_faithfulness_all_supported():
    evaluator = _mock_evaluator([
        json.dumps(["Revenue was $1B", "Growth was 10%"]),  # extract claims
        json.dumps([True, True]),  # verify claims
    ])
    score = evaluator.faithfulness(
        question="What was revenue?",
        answer="Revenue was $1B with 10% growth.",
        contexts=["Revenue reached $1B. Growth was 10%."],
    )
    assert score == 1.0


def test_faithfulness_partial_support():
    evaluator = _mock_evaluator([
        json.dumps(["Revenue was $1B", "Growth was 10%"]),
        json.dumps([True, False]),
    ])
    score = evaluator.faithfulness(
        question="What was revenue?",
        answer="Revenue was $1B with 10% growth.",
        contexts=["Revenue reached $1B."],
    )
    assert score == 0.5


def test_faithfulness_empty_contexts():
    evaluator = _mock_evaluator([])
    score = evaluator.faithfulness("Q?", "Answer", [])
    assert score == 0.0


def test_faithfulness_empty_answer():
    evaluator = _mock_evaluator([])
    score = evaluator.faithfulness("Q?", "", ["context"])
    assert score == 0.0


# --- Answer Relevancy ---


def test_answer_relevancy_llm_fallback():
    evaluator = _mock_evaluator(["0.85"])
    score = evaluator.answer_relevancy("What was revenue?", "Revenue was $1B.")
    assert score == 0.85


def test_answer_relevancy_empty_answer():
    evaluator = _mock_evaluator([])
    score = evaluator.answer_relevancy("Q?", "")
    assert score == 0.0


def test_answer_relevancy_with_embedder():
    evaluator = _mock_evaluator([
        json.dumps(["What was the revenue?", "How much revenue?", "Revenue amount?"]),
    ])
    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [1.0, 0.0]

    score = evaluator.answer_relevancy(
        "What was revenue?", "Revenue was $1B.", embedder=mock_embedder,
    )
    # All generated questions embed to the same vector as original → cosine sim = 1.0
    assert score == 1.0


# --- Context Precision ---


def test_context_precision_all_relevant():
    evaluator = _mock_evaluator([json.dumps([True, True])])
    score = evaluator.context_precision(
        "What was revenue?", ["ctx1", "ctx2"], "$1B",
    )
    assert score == 1.0


def test_context_precision_first_irrelevant():
    evaluator = _mock_evaluator([json.dumps([False, True])])
    score = evaluator.context_precision(
        "What was revenue?", ["irrelevant", "Revenue was $1B"], "$1B",
    )
    # MAP: only second is relevant, precision at rank 2 = 1/2
    assert score == 0.5


def test_context_precision_empty():
    evaluator = _mock_evaluator([])
    score = evaluator.context_precision("Q?", [], "answer")
    assert score == 0.0


# --- Context Recall ---


def test_context_recall_all_attributable():
    evaluator = _mock_evaluator([
        json.dumps({
            "claims": ["Revenue was $1B", "Growth was 10%"],
            "attributable": [True, True],
        }),
    ])
    score = evaluator.context_recall("Q?", ["context"], "Revenue was $1B with 10% growth")
    assert score == 1.0


def test_context_recall_partial():
    evaluator = _mock_evaluator([
        json.dumps({
            "claims": ["Revenue was $1B", "Growth was 10%"],
            "attributable": [True, False],
        }),
    ])
    score = evaluator.context_recall("Q?", ["context"], "Revenue was $1B with 10% growth")
    assert score == 0.5


def test_context_recall_empty_ground_truth():
    evaluator = _mock_evaluator([])
    score = evaluator.context_recall("Q?", ["ctx"], "")
    assert score == 0.0


# --- Evaluate (aggregate) ---


def test_evaluate_returns_all_metrics():
    evaluator = _mock_evaluator([
        # faithfulness: extract + verify
        json.dumps(["claim1"]),
        json.dumps([True]),
        # answer_relevancy (LLM fallback)
        "0.9",
        # context_precision
        json.dumps([True]),
        # context_recall
        json.dumps({"claims": ["claim1"], "attributable": [True]}),
    ])
    scores = evaluator.evaluate(
        question="Q?",
        answer="Answer",
        contexts=["context"],
        ground_truth="truth",
    )
    assert scores.faithfulness == 1.0
    assert scores.answer_relevancy == 0.9
    assert scores.context_precision == 1.0
    assert scores.context_recall == 1.0
