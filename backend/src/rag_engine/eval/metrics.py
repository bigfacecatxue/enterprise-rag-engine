"""Evaluation metrics: evidence matching, and Claude as judge."""

from __future__ import annotations

import logging
import math
import re

from rag_engine.config import settings
from rag_engine.eval.models import MetricScores
from rag_engine.llm.claude_code import ClaudeCodeClient, ClaudeCodeError, UsageLimitError

logger = logging.getLogger(__name__)

# Relative difference allowed between a numeric answer and the expected one.
NUMERIC_TOLERANCE = 0.01


def _strip_markdown(text: str) -> str:
    """Remove markdown formatting to get plain text for matching.

    Tables are linearized first (cleans <br> and bold within cells),
    then remaining markdown syntax is stripped.
    """
    from rag_engine.utils.table import linearize_tables_in_text

    # Linearize tables first (cleans <br> and bold within cells)
    text = linearize_tables_in_text(text)
    # Remove remaining HTML tags (<br>, <b>, etc.)
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove bold/italic markers
    text = re.sub(r"\*{1,3}", "", text)
    # Remove markdown table separator rows (|---|---|)
    text = re.sub(r"\|[-:\s]+\|[-:\s|]+", " ", text)
    # Replace pipe characters (table cell separators) with spaces
    text = text.replace("|", " ")
    # Remove markdown heading markers
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Collapse whitespace
    return " ".join(text.split())


def evidence_found(parsed_text: str, evidence_text: str) -> tuple[bool, float]:
    """Check if key content from evidence_text is present in parsed_text.

    Returns (found, content_recall) where content_recall is 0.0-1.0.

    Measures **content word recall**: what fraction of meaningful words
    (numbers, financial terms, long words) from the evidence appear in the
    parsed text. This correctly ignores trivial formatting differences
    (extra whitespace, page numbers, reordering) that don't affect
    downstream retrieval or generation quality.
    """
    if not evidence_text or not parsed_text:
        return False, 0.0

    norm_parsed = " ".join(_strip_markdown(parsed_text).lower().split())
    norm_evidence = " ".join(_strip_markdown(evidence_text).lower().split())

    # Fast path: exact containment
    if norm_evidence in norm_parsed:
        return True, 1.0

    # Extract content words from evidence (skip stopwords and trivial tokens)
    evidence_words = norm_evidence.split()
    content_words = _extract_content_words(evidence_words)

    if not content_words:
        return True, 1.0

    # Build a word set from the parsed text for O(1) lookups
    # Strip punctuation from parsed words so "revenue," matches "revenue"
    parsed_word_set = set(norm_parsed.split()) | {
        w.strip(".,;:!?()[]\"'|*#-") for w in norm_parsed.split()
    }

    # Count how many content words appear in parsed text
    found_count = sum(1 for w in content_words if w in parsed_word_set)
    recall = found_count / len(content_words)

    found = recall >= 0.7
    return found, round(recall, 4)


# Common English stopwords + single-char tokens to skip during content matching
_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "not",
    "no", "nor", "so", "if", "than", "that", "this", "these", "those",
    "it", "its", "we", "our", "us", "they", "their", "them", "he", "she",
    "his", "her", "who", "which", "what", "when", "where", "how", "all",
    "each", "both", "more", "most", "other", "some", "such", "only",
    "also", "into", "over", "after", "before", "between", "through",
    "during", "about", "up", "out", "then", "per", "any",
})


def _extract_content_words(words: list[str]) -> list[str]:
    """Extract meaningful content words from evidence, skipping stopwords.

    Keeps: numbers (including formatted like $1,234), financial terms,
    and words with 4+ characters. This focuses the recall metric on
    information that matters for downstream RAG quality.
    """
    content: list[str] = []
    for w in words:
        # Strip common punctuation + markdown artifacts for classification
        clean = w.strip(".,;:!?()[]\"'|*#-")
        if not clean:
            continue
        # Always keep tokens containing digits (financial numbers)
        if any(c.isdigit() for c in clean):
            content.append(clean)
        # Keep words that are not stopwords and have meaningful length
        elif clean not in _STOPWORDS and len(clean) >= 3:
            content.append(clean)
    return content


# --- LLM judge ---

GROUNDING_SYSTEM = """\
You grade the retrieval and grounding of a financial question-answering system. \
Judge only from the text given, never from your own knowledge of the companies."""

GROUNDING_PROMPT = """\
Grade three things independently.

1. answer_claims: every factual claim in the ANSWER, and whether the CONTEXTS \
support it. A calculated figure is supported if its inputs are in the contexts \
and the arithmetic is right. Ignore the EXPECTED ANSWER here. Statements that \
information is missing are not claims. Use an empty list if there are no claims.
2. contexts: for each context, in order, whether it helps answer the QUESTION.
3. expected_facts: the facts needed to reach the EXPECTED ANSWER, and whether \
the CONTEXTS contain them. For a calculated figure, the facts are its inputs.

QUESTION: {question}

EXPECTED ANSWER: {expected}

ANSWER:
{answer}

CONTEXTS:
{contexts}"""

CORRECTNESS_SYSTEM = """\
You grade answers to financial questions against a reference answer."""

CORRECTNESS_PROMPT = """\
Compare the ANSWER with the EXPECTED ANSWER and choose a verdict:
- "refusal": the answer declines or says the information is unavailable, and \
the expected answer does not say the same.
- "correct": it reaches the same conclusion. Extra detail is fine. Differences \
in rounding, units or wording are fine.
- "incorrect": it reaches a different conclusion, contradicts the expected \
answer, or omits an essential part of it.

If the expected answer is essentially one number, also give expected_value and \
answer_value: both numbers converted to the same unit (for example both in USD \
millions, or both in percent). Otherwise set both to null. Copy values as \
written, with decreases and losses as negative numbers in both; do not \
recalculate or correct them.

Also rate relevancy from 0.0 to 1.0: how directly the answer addresses the \
question, whether or not it is correct.

QUESTION: {question}

EXPECTED ANSWER: {expected}

ANSWER:
{answer}"""


def _object(**properties: dict) -> dict:
    """JSON schema for an object whose properties are all required."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _list_of(**properties: dict) -> dict:
    return {"type": "array", "items": _object(**properties)}


_STR, _BOOL = {"type": "string"}, {"type": "boolean"}
_NUMBER_OR_NULL = {"type": ["number", "null"]}

# Each claim carries its own verdict, so the two can never get out of step.
GROUNDING_SCHEMA = _object(
    answer_claims=_list_of(claim=_STR, supported=_BOOL),
    contexts=_list_of(index={"type": "integer"}, relevant=_BOOL),
    expected_facts=_list_of(fact=_STR, found=_BOOL),
)
CORRECTNESS_SCHEMA = _object(
    reason=_STR,
    expected_value=_NUMBER_OR_NULL,
    answer_value=_NUMBER_OR_NULL,
    verdict={"type": "string", "enum": ["correct", "incorrect", "refusal"]},
    relevancy={"type": "number"},
)


def numbers_match(expected: float, actual: float) -> bool:
    """Decide whether a numeric answer counts as correct.

    Both values are already in the same unit. Accepts a relative difference of
    up to NUMERIC_TOLERANCE, or an answer that gives the expected value when
    rounded to the same number of decimals (0.447 matches an expected 0.4).
    """
    if math.isclose(expected, actual, rel_tol=0.0, abs_tol=abs(expected) * NUMERIC_TOLERANCE):
        return True
    decimals = len(f"{expected:.10f}".rstrip("0").partition(".")[2])
    # Anything can round to 0, so an expected 0 must be matched exactly.
    return expected != 0 and round(actual, decimals) == expected


def average_precision(relevance: list[bool]) -> float:
    """Average precision over ranked contexts: rewards relevant ones ranked first."""
    hits = 0
    total = 0.0
    for rank, relevant in enumerate(relevance, 1):
        if relevant:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


class MetricEvaluator:
    """Scores answers with Claude as judge, using the Claude subscription."""

    def __init__(self, client: ClaudeCodeClient | None = None, model: str = "") -> None:
        self._client = client or ClaudeCodeClient(cache_dir=settings.eval_llm_cache_dir)
        self._model = model or settings.eval_model

    def evaluate(
        self, question: str, answer: str, contexts: list[str], ground_truth: str
    ) -> MetricScores:
        """Score one answer. Judge failures are recorded in `errors`, not as 0."""
        scores = MetricScores()
        for name, grade in (
            ("correctness", self._grade_correctness),
            ("grounding", self._grade_grounding),
        ):
            try:
                grade(scores, question, answer, contexts, ground_truth)
            except UsageLimitError:
                raise  # every later call would fail too: stop the run
            except ClaudeCodeError as exc:
                logger.warning("Judge failed (%s): %s", name, exc)
                scores.errors[name] = str(exc)
        return scores

    def _grade_correctness(
        self,
        scores: MetricScores,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth: str,
    ) -> None:
        reply = self._client.run(
            CORRECTNESS_PROMPT.format(
                question=question, expected=ground_truth, answer=answer
            ),
            model=self._model,
            system=CORRECTNESS_SYSTEM,
            schema=CORRECTNESS_SCHEMA,
            effort=settings.eval_effort,
        )
        verdict = reply["verdict"]
        expected, actual = reply["expected_value"], reply["answer_value"]
        # The judge reads the numbers; code applies the tolerance, so the rule
        # is the same for every question.
        if verdict != "refusal" and expected is not None and actual is not None:
            verdict = "correct" if numbers_match(expected, actual) else "incorrect"
        scores.correctness = verdict
        scores.correctness_reason = reply["reason"]
        scores.answer_relevancy = max(0.0, min(1.0, reply["relevancy"]))

    def _grade_grounding(
        self,
        scores: MetricScores,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth: str,
    ) -> None:
        if not contexts:
            # Nothing was retrieved: a real zero for retrieval, not a judge error.
            scores.context_precision = scores.context_recall = 0.0
            return
        reply = self._client.run(
            GROUNDING_PROMPT.format(
                question=question,
                expected=ground_truth,
                answer=answer,
                contexts="\n\n".join(
                    f"[Context {i}]\n{c}" for i, c in enumerate(contexts, 1)
                ),
            ),
            model=self._model,
            system=GROUNDING_SYSTEM,
            schema=GROUNDING_SCHEMA,
            effort=settings.eval_effort,
        )
        claims = [c["supported"] for c in reply["answer_claims"]]
        if claims:
            scores.faithfulness = sum(claims) / len(claims)

        relevance = {c["index"]: c["relevant"] for c in reply["contexts"]}
        if sorted(relevance) == list(range(1, len(contexts) + 1)):
            scores.context_precision = average_precision(
                [relevance[i] for i in sorted(relevance)]
            )
        else:
            scores.errors["context_precision"] = (
                f"judge graded contexts {sorted(relevance)}, expected 1-{len(contexts)}"
            )

        facts = [f["found"] for f in reply["expected_facts"]]
        if facts:
            scores.context_recall = sum(facts) / len(facts)
        else:
            scores.errors["context_recall"] = "judge listed no expected facts"
