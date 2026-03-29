"""RAGAS-style evaluation metrics using Claude as judge."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

from rag_engine.config import settings

if TYPE_CHECKING:
    from anthropic import Anthropic

    from rag_engine.eval.models import MetricScores

logger = logging.getLogger(__name__)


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


class MetricEvaluator:
    """Computes RAGAS-style metrics using Claude API calls."""

    def __init__(
        self,
        client: Anthropic | None = None,
        api_key: str = "",
        model: str = "",
    ) -> None:
        self._client = client
        self._api_key = api_key or settings.anthropic_api_key
        self._model = model or settings.eval_model

    @property
    def client(self) -> Anthropic | None:
        """Lazy-load the Anthropic client."""
        if self._client is None and self._api_key:
            try:
                from anthropic import Anthropic

                self._client = Anthropic(api_key=self._api_key)
            except ImportError:
                logger.warning("anthropic package not installed")
        return self._client

    def _call_llm(self, prompt: str) -> str:
        """Make a single Claude API call and return the text response."""
        client = self.client
        if client is None:
            return ""
        response = client.messages.create(
            model=self._model,
            max_tokens=2048,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    # --- Faithfulness ---

    def faithfulness(self, question: str, answer: str, contexts: list[str]) -> float:
        """Extract claims from answer, verify each against contexts.

        Returns ratio of supported claims (0.0 - 1.0).
        """
        if not answer or not contexts:
            return 0.0

        # Step 1: Extract claims
        extract_prompt = (
            "Extract all factual claims from the following answer to a question.\n"
            "Return a JSON array of strings, one per claim. Only return the JSON array.\n\n"
            f"Question: {question}\n"
            f"Answer: {answer}"
        )
        claims_raw = self._call_llm(extract_prompt)
        claims = _parse_json_list(claims_raw)
        if not claims:
            return 0.0

        # Step 2: Verify each claim
        context_block = "\n\n".join(f"[Context {i+1}]: {c}" for i, c in enumerate(contexts))
        verify_prompt = (
            "For each claim below, determine if it is supported by the provided contexts.\n"
            "Return a JSON array of booleans (true if supported, false if not).\n"
            "Only return the JSON array.\n\n"
            f"Contexts:\n{context_block}\n\n"
            f"Claims: {json.dumps(claims)}"
        )
        verdicts_raw = self._call_llm(verify_prompt)
        verdicts = _parse_json_list(verdicts_raw)

        if not verdicts:
            return 0.0

        if len(verdicts) != len(claims):
            return 0.0

        supported = sum(1 for v in verdicts if v is True)
        return supported / len(claims)

    # --- Answer Relevancy ---

    def answer_relevancy(
        self,
        question: str,
        answer: str,
        embedder: object | None = None,
    ) -> float:
        """Generate N hypothetical questions from the answer, compute cosine similarity
        to original question. Returns mean similarity (0.0 - 1.0).

        If no embedder is available, falls back to LLM-based relevance scoring.
        """
        if not answer:
            return 0.0

        if embedder is not None and hasattr(embedder, "embed_query"):
            return self._answer_relevancy_embedding(question, answer, embedder)

        return self._answer_relevancy_llm(question, answer)

    def _answer_relevancy_embedding(
        self, question: str, answer: str, embedder: object
    ) -> float:
        """Embedding-based answer relevancy."""
        gen_prompt = (
            "Generate 3 questions that the following answer could be responding to.\n"
            "Return a JSON array of 3 question strings. Only return the JSON array.\n\n"
            f"Answer: {answer}"
        )
        questions_raw = self._call_llm(gen_prompt)
        generated_qs = _parse_json_list(questions_raw)
        if not generated_qs:
            return 0.0

        original_vec = embedder.embed_query(question)  # type: ignore[union-attr]
        similarities = []
        for gq in generated_qs:
            gq_vec = embedder.embed_query(gq)  # type: ignore[union-attr]
            sim = _cosine_similarity(original_vec, gq_vec)
            similarities.append(max(0.0, sim))

        return sum(similarities) / len(similarities) if similarities else 0.0

    def _answer_relevancy_llm(self, question: str, answer: str) -> float:
        """LLM-based fallback for answer relevancy."""
        prompt = (
            "Rate how relevant the following answer is to the question on a scale of 0.0 to 1.0.\n"
            "Return ONLY a single number between 0.0 and 1.0.\n\n"
            f"Question: {question}\n"
            f"Answer: {answer}"
        )
        raw = self._call_llm(prompt)
        return _parse_float(raw)

    # --- Context Precision ---

    def context_precision(
        self, question: str, contexts: list[str], ground_truth: str
    ) -> float:
        """Judge relevance of each context to question+ground_truth.

        Computes average precision (MAP-style) over ranked contexts.
        """
        if not contexts:
            return 0.0

        context_block = "\n\n".join(f"[Context {i+1}]: {c}" for i, c in enumerate(contexts))
        prompt = (
            "For each context below, determine if it is relevant to answering the question "
            "given the ground truth answer.\n"
            "Return a JSON array of booleans (true if relevant, false if not).\n"
            "Only return the JSON array.\n\n"
            f"Question: {question}\n"
            f"Ground truth answer: {ground_truth}\n\n"
            f"Contexts:\n{context_block}"
        )
        raw = self._call_llm(prompt)
        relevance = _parse_json_list(raw)

        if not relevance:
            return 0.0

        if len(relevance) != len(contexts):
            return 0.0

        # Compute MAP-style average precision
        relevant_count = 0
        precision_sum = 0.0
        for i, is_rel in enumerate(relevance):
            if is_rel is True:
                relevant_count += 1
                precision_sum += relevant_count / (i + 1)

        return precision_sum / relevant_count if relevant_count > 0 else 0.0

    # --- Context Recall ---

    def context_recall(
        self, question: str, contexts: list[str], ground_truth: str
    ) -> float:
        """Break ground truth into claims, check if each is attributable to a context.

        Returns ratio of attributable claims (0.0 - 1.0).
        """
        if not ground_truth or not contexts:
            return 0.0

        context_block = "\n\n".join(f"[Context {i+1}]: {c}" for i, c in enumerate(contexts))
        prompt = (
            "Given the ground truth answer and retrieved contexts, determine for each "
            "claim in the ground truth whether it can be attributed to the contexts.\n\n"
            "Step 1: Break the ground truth into individual claims.\n"
            "Step 2: For each claim, check if it is supported by any context.\n\n"
            "Return a JSON object with two keys:\n"
            '- "claims": array of claim strings\n'
            '- "attributable": array of booleans (true if attributable to contexts)\n\n'
            f"Question: {question}\n"
            f"Ground truth: {ground_truth}\n\n"
            f"Contexts:\n{context_block}"
        )
        raw = self._call_llm(prompt)

        try:
            parsed = json.loads(_extract_json(raw))
            claims = parsed.get("claims", [])
            attributable = parsed.get("attributable", [])
        except (json.JSONDecodeError, AttributeError):
            return 0.0

        if not claims or not attributable:
            return 0.0

        if len(attributable) != len(claims):
            return 0.0

        supported = sum(1 for a in attributable if a is True)
        return supported / len(claims)

    # --- Aggregate ---

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth: str,
        embedder: object | None = None,
    ) -> MetricScores:
        """Compute all four metrics and return a MetricScores object."""
        from rag_engine.eval.models import MetricScores

        return MetricScores(
            faithfulness=self.faithfulness(question, answer, contexts),
            answer_relevancy=self.answer_relevancy(question, answer, embedder),
            context_precision=self.context_precision(question, contexts, ground_truth),
            context_recall=self.context_recall(question, contexts, ground_truth),
        )


# --- Helpers ---


def _extract_json(text: str) -> str:
    """Extract JSON from text that may contain markdown fences."""
    # Try to find JSON in code blocks
    match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def _parse_json_list(text: str) -> list:
    """Parse a JSON array from LLM output."""
    try:
        result = json.loads(_extract_json(text))
        if isinstance(result, list):
            return result
    except (json.JSONDecodeError, TypeError):
        pass
    return []


def _parse_float(text: str) -> float:
    """Parse a float from LLM output, clamped to [0.0, 1.0]."""
    try:
        match = re.search(r"(\d+\.?\d*)", text.strip())
        if match:
            return max(0.0, min(1.0, float(match.group(1))))
    except (ValueError, TypeError):
        pass
    return 0.0


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
