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
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
