from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .models import RetrievalHit


@dataclass(frozen=True)
class CachedAnswer:
    answer: str
    allowed: bool
    reason: str
    hits: tuple[RetrievalHit, ...]


def _cosine(left: list[float], right: list[float]) -> float:
    # Query vectors are L2-normalized (E5 / HashingEmbedder), so cosine == dot.
    return sum(a * b for a, b in zip(left, right))


class SemanticAnswerCache:
    """Tiny in-process semantic cache keyed by the query embedding.

    A near-duplicate query (cosine >= ``similarity``) short-circuits retrieval and
    generation. Kept honest: the pipeline tags cache hits in telemetry so cold-path
    latency reporting can exclude them.
    """

    def __init__(self, similarity: float = 0.92, capacity: int = 256) -> None:
        self.similarity = similarity
        self.capacity = capacity
        self._entries: deque[tuple[list[float], CachedAnswer]] = deque(maxlen=capacity)

    def get(self, query_vector: list[float]) -> CachedAnswer | None:
        best: CachedAnswer | None = None
        best_score = self.similarity
        for vector, cached in self._entries:
            score = _cosine(query_vector, vector)
            if score >= best_score:
                best_score = score
                best = cached
        return best

    def put(self, query_vector: list[float], cached: CachedAnswer) -> None:
        self._entries.append((list(query_vector), cached))

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
