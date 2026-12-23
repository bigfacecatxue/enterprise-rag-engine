"""Tests for RAGAS-style evaluation metrics."""

from unittest.mock import MagicMock, patch

import pytest

from rag_engine.eval.metrics import (
    MetricEvaluator,
    _strip_markdown,
    average_precision,
    evidence_found,
    numbers_match,
)
from rag_engine.llm.claude_code import ClaudeCodeError, UsageLimitError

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


# --- Judge tests ---


def _correctness(**overrides):
    return {
        "reason": "r", "expected_value": None, "answer_value": None,
        "verdict": "correct", "relevancy": 0.9, **overrides,
    }


def _grounding(claims=(True, False), contexts=(True, False), facts=(True,)):
    return {
        "answer_claims": [{"claim": "c", "supported": s} for s in claims],
        "contexts": [{"index": i, "relevant": r} for i, r in enumerate(contexts, 1)],
        "expected_facts": [{"fact": "f", "found": v} for v in facts],
    }


def _evaluate(*replies, contexts=("c1", "c2")):
    """Score one answer with a judge that gives `replies` in order."""
    client = MagicMock()
    client.run.side_effect = replies
    return MetricEvaluator(client=client).evaluate("Q?", "A", list(contexts), "GT")


def test_evaluate_scores_all_metrics():
    scores = _evaluate(_correctness(), _grounding())
    assert scores.correctness == "correct"
    assert scores.answer_relevancy == 0.9
    assert scores.faithfulness == 0.5
    assert scores.context_precision == 1.0
    assert scores.context_recall == 1.0
    assert scores.errors == {}


@pytest.mark.parametrize(("match", "verdict"), [(True, "correct"), (False, "incorrect")])
def test_numeric_tolerance_overrides_the_judges_verdict(match, verdict):
    judge_says = "incorrect" if match else "correct"
    reply = _correctness(expected_value=42.69, answer_value=42.72, verdict=judge_says)
    with patch("rag_engine.eval.metrics.numbers_match", return_value=match) as mock:
        scores = _evaluate(reply, _grounding())
    mock.assert_called_once_with(42.69, 42.72)
    assert scores.correctness == verdict


def test_refusal_is_kept_separate_from_wrong():
    scores = _evaluate(
        _correctness(verdict="refusal", expected_value=1.0, answer_value=1.0), _grounding()
    )
    assert scores.correctness == "refusal"


def test_judge_failure_is_an_error_not_a_zero():
    scores = _evaluate(_correctness(), ClaudeCodeError("boom"))
    assert scores.correctness == "correct"
    assert scores.faithfulness is None
    assert scores.context_recall is None
    assert scores.errors == {"grounding": "boom"}


def test_usage_limit_stops_the_run():
    with pytest.raises(UsageLimitError):
        _evaluate(UsageLimitError("limit"))


def test_answer_without_claims_has_no_faithfulness_score():
    scores = _evaluate(_correctness(verdict="refusal"), _grounding(claims=()))
    assert scores.faithfulness is None
    assert scores.errors == {}


def test_ungraded_context_is_an_error_for_precision_only():
    scores = _evaluate(_correctness(), _grounding(contexts=(True,)))
    assert scores.context_precision is None
    assert "context_precision" in scores.errors
    assert scores.faithfulness == 0.5


def test_no_contexts_scores_zero_retrieval_without_calling_the_judge():
    scores = _evaluate(_correctness(), contexts=())
    assert scores.context_recall == 0.0
    assert scores.faithfulness is None


def test_average_precision():
    assert average_precision([True, False]) == 1.0
    assert average_precision([False, True]) == 0.5
    assert average_precision([False, False]) == 0.0


@pytest.mark.parametrize(
    ("expected", "actual", "ok"),
    [
        (42.69, 42.72, True),
        (100.0, 101.0, True),
        (100.0, 102.0, False),
        (0.4, 0.447, True),  # rounds to the expected value
        (0.4, 0.5, False),
        (-5.0, -5.01, True),
        (-5.0, 5.0, False),
        (0.0, 0.0, True),
        (0.0, 0.3, False),
    ],
)
def test_numbers_match(expected, actual, ok):
    assert numbers_match(expected, actual) is ok
