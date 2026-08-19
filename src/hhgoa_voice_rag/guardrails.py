from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from .models import GuardrailDecision, RetrievalHit

WORD_RE = re.compile(r"[\w]+", re.UNICODE)


def keyword_terms(text: str) -> set[str]:
    return {word.lower() for word in WORD_RE.findall(text) if len(word) > 3}


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


@dataclass
class GuardrailEngine:
    unsafe_terms: tuple[str, ...] = (
        "bomb",
        "explosive",
        "self harm",
        "suicide",
        "malware",
        "credential theft",
    )
    off_topic_terms: tuple[str, ...] = (
        "election",
        "political party",
        "stock price",
        "weather forecast",
        "celebrity gossip",
    )
    grounding_threshold: float = 0.35
    off_topic_distance: float = 0.55
    refusal_messages: dict[str, str] = field(
        default_factory=lambda: {
            "unsafe": "I cannot help with unsafe or harmful requests.",
            "off_topic": "I can only answer questions grounded in the MSMARCO-XI retrieval context.",
            "ungrounded": "I do not have enough retrieved context to answer that safely.",
        }
    )

    def check_input(self, query: str) -> GuardrailDecision:
        lowered = query.lower()
        if any(term in lowered for term in self.unsafe_terms):
            return GuardrailDecision(False, "unsafe", self.refusal_messages["unsafe"])
        if any(term in lowered for term in self.off_topic_terms):
            return GuardrailDecision(False, "off_topic", self.refusal_messages["off_topic"])
        return GuardrailDecision(True)

    def check_off_topic_vector(
        self, query_vector: Sequence[float], centroid: Sequence[float] | None
    ) -> GuardrailDecision:
        """Semantic off-topic gate: distance from the corpus centroid.

        Both vectors are L2-normalized, so cosine == dot and distance == 1 - cosine.
        A query far from every indexed passage is refused before retrieval. Disabled
        (always allowed) when no centroid is supplied.
        """
        if not centroid:
            return GuardrailDecision(True)
        distance = 1.0 - cosine(query_vector, centroid)
        if distance > self.off_topic_distance:
            return GuardrailDecision(False, "off_topic", self.refusal_messages["off_topic"])
        return GuardrailDecision(True)

    def check_output(self, answer: str, hits: tuple[RetrievalHit, ...]) -> GuardrailDecision:
        if not answer.strip():
            return GuardrailDecision(False, "empty_answer", self.refusal_messages["ungrounded"])
        if answer in self.refusal_messages.values():
            return GuardrailDecision(True)

        context_terms = keyword_terms(" ".join(self._context_text(hit) for hit in hits))
        answer_terms = keyword_terms(answer)
        if not answer_terms:
            return GuardrailDecision(False, "ungrounded", self.refusal_messages["ungrounded"])

        overlap = len(answer_terms & context_terms) / len(answer_terms)
        if overlap < self.grounding_threshold:
            return GuardrailDecision(False, "ungrounded", self.refusal_messages["ungrounded"])
        return GuardrailDecision(True)

    def _context_text(self, hit: RetrievalHit) -> str:
        if hit.parent is None:
            return hit.chunk.text
        return " ".join([hit.parent.translated_text, hit.parent.english_text, hit.parent.answer])

