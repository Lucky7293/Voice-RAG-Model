from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceRecord:
    record_id: str
    query: str
    answer: str
    language: str
    translated_passages: tuple[str, ...]
    english_passages: tuple[str, ...]
    selected: tuple[int, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParentDocument:
    parent_id: str
    record_id: str
    passage_index: int
    language: str
    query: str
    answer: str
    translated_text: str
    english_text: str
    selected: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    parent_id: str
    text: str
    embedding_text: str
    language: str
    selected: bool
    strategy: str
    start_token: int
    end_token: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalHit:
    chunk: Chunk
    score: float
    parent: ParentDocument | None = None


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    provider: str
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    reason: str = "allowed"
    message: str = ""


@dataclass(frozen=True)
class PipelineResult:
    query: str
    answer: str
    allowed: bool
    reason: str
    hits: tuple[RetrievalHit, ...]
    timings_ms: dict[str, float]
    total_latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)

