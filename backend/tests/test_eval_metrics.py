"""Tests for RAGAS-style evaluation metrics."""

import json
from unittest.mock import MagicMock

from rag_engine.eval.metrics import (
    MetricEvaluator,
    _cosine_similarity,
    _parse_float,
    _parse_json_list,
    _strip_markdown,
    evidence_found,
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


# --- _strip_markdown tests ---


def test_strip_markdown_table():
    md = "| Revenue | 2022 | 2021 |\n|---|---|---|\n| Total | 100 | 90 |"
    result = _strip_markdown(md)
    assert "|" not in result
    assert "---" not in result
    assert "Revenue" in result
    assert "100" in result


def test_strip_markdown_bold():
    assert _strip_markdown("**Revenue** was $1B") == "Revenue was $1B"


def test_strip_markdown_html_tags():
    assert _strip_markdown("line1<br>line2") == "line1 line2"


def test_strip_markdown_headings():
    assert _strip_markdown("# Section Title\nContent") == "Section Title Content"


def test_strip_markdown_plain_text_unchanged():
    text = "Revenue was $1 billion in fiscal year 2024."
    assert _strip_markdown(text) == text


def test_strip_markdown_linearizes_table():
    md = "| Item | Amount |\n|---|---|\n| Revenue | $100M |"
    result = _strip_markdown(md)
    assert "Item: Revenue" in result
    assert "Amount: $100M" in result
    assert "|" not in result


def test_strip_markdown_cleans_br_in_table():
    md = "|**Net**<br>**Sales**|**$**<br>**1,560**|\n|---|---|\n| Total | $2B |"
    result = _strip_markdown(md)
    assert "<br>" not in result
    assert "**" not in result


# --- evidence_found tests ---


def test_evidence_found_exact_match():
    parsed = "The company reported revenue of $1B in fiscal year 2024."
    evidence = "revenue of $1B"
    found, score = evidence_found(parsed, evidence)
    assert found is True
    assert score == 1.0


def test_evidence_found_case_insensitive():
    parsed = "REVENUE WAS $1 BILLION IN FY2024."
    evidence = "revenue was $1 billion"
    found, score = evidence_found(parsed, evidence)
    assert found is True
    assert score == 1.0


def test_evidence_found_whitespace_normalization():
    parsed = "Revenue   was\n$1B   in  fiscal   year."
    evidence = "Revenue was $1B in fiscal year."
    found, score = evidence_found(parsed, evidence)
    assert found is True
    assert score == 1.0


def test_evidence_found_not_present():
    parsed = "The company reported expenses of $500M."
    evidence = "revenue of $1B in fiscal year 2024"
    found, score = evidence_found(parsed, evidence)
    assert found is False
    assert score < 0.7


def test_evidence_found_empty_evidence():
    found, score = evidence_found("some text", "")
    assert found is False
    assert score == 0.0


def test_evidence_found_empty_parsed():
    found, score = evidence_found("", "some evidence")
    assert found is False
    assert score == 0.0


def test_evidence_found_fuzzy_partial():
    parsed = "Revenue reached approximately $1.0 billion in FY2024, representing growth."
    evidence = "Revenue reached $1.0 billion in FY2024"
    found, score = evidence_found(parsed, evidence)
    assert found is True
    assert score >= 0.7


def test_evidence_found_markdown_table_vs_plain_evidence():
    """Markdown table in parsed text should match plain-text evidence."""
    parsed = "| | 2022 | 2021 |\n|---|---|---|\n| Revenue | $1,234 | $1,100 |\n| Cost | $567 | $500 |"
    evidence = "Revenue $1,234"
    found, score = evidence_found(parsed, evidence)
    assert found is True
    assert score >= 0.7


def test_evidence_found_bold_markdown():
    """Bold markdown formatting should not prevent matching."""
    parsed = "**Total Revenue** was **$1B** in FY2024."
    evidence = "Total Revenue was $1B in FY2024"
    found, score = evidence_found(parsed, evidence)
    assert found is True


def test_evidence_found_scattered_fragments_rejected():
    """Scattered single-character matches should NOT produce a high score."""
    parsed = (
        "The board approved a new strategy for growth in the Asia-Pacific region. "
        "Operating expenses were reduced by 15% year-over-year."
    )
    evidence = "revenue was $1B"
    found, score = evidence_found(parsed, evidence)
    assert found is False
    assert score < 0.7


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


def test_faithfulness_mismatched_verdicts_length():
    """If LLM returns fewer verdicts than claims, return 0.0."""
    evaluator = _mock_evaluator([
        json.dumps(["Claim A", "Claim B", "Claim C"]),  # 3 claims
        json.dumps([True, False]),  # only 2 verdicts
    ])
    score = evaluator.faithfulness("Q?", "Answer", ["context"])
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


def test_context_precision_mismatched_relevance_length():
    """If LLM returns fewer relevance booleans than contexts, return 0.0."""
    evaluator = _mock_evaluator([json.dumps([True])])  # 1 bool for 3 contexts
    score = evaluator.context_precision("Q?", ["c1", "c2", "c3"], "answer")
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


def test_context_recall_mismatched_attributable_length():
    """If LLM returns fewer attributable booleans than claims, return 0.0."""
    evaluator = _mock_evaluator([
        json.dumps({
            "claims": ["Claim A", "Claim B", "Claim C"],
            "attributable": [True, False],  # only 2 for 3 claims
        }),
    ])
    score = evaluator.context_recall("Q?", ["ctx"], "ground truth")
    assert score == 0.0


# --- Cosine similarity edge cases ---


def test_cosine_similarity_mismatched_dimensions():
    """Mismatched vector lengths should raise ValueError."""
    import pytest
    with pytest.raises(ValueError):
        _cosine_similarity([1, 0, 0], [1, 0])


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
