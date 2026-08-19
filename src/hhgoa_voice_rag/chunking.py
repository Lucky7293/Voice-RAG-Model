from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import blake2b

from .models import Chunk, ParentDocument, SourceRecord

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;:।॥؟۔])\s+|\n+")
TOKEN_RE = re.compile(r"\S+", re.UNICODE)


def stable_id(*parts: object, size: int = 12) -> str:
    digest = blake2b("|".join(str(part) for part in parts).encode("utf-8"), digest_size=size)
    return digest.hexdigest()


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def split_sentences(text: str) -> list[str]:
    candidates = [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]
    return candidates or [text.strip()]


def fixed_windows(text: str, max_tokens: int, overlap_tokens: int) -> list[tuple[str, int, int]]:
    words = tokens(text)
    if not words:
        return []
    step = max(1, max_tokens - overlap_tokens)
    windows: list[tuple[str, int, int]] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_tokens)
        windows.append((" ".join(words[start:end]), start, end))
        if end == len(words):
            break
        start += step
    return windows


@dataclass(frozen=True)
class ChunkingConfig:
    max_child_tokens: int = 160
    overlap_ratio: float = 0.18
    fallback_child_tokens: int = 96
    metadata_aware: bool = True
    emit_longdoc: bool = True
    longdoc_min_children: int = 2

    @property
    def overlap_tokens(self) -> int:
        return max(1, round(self.max_child_tokens * self.overlap_ratio))


class MultiStrategyChunker:
    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()

    def chunk_record(self, record: SourceRecord) -> tuple[tuple[ParentDocument, ...], tuple[Chunk, ...]]:
        parents: list[ParentDocument] = []
        chunks: list[Chunk] = []
        passage_count = max(len(record.translated_passages), len(record.english_passages))

        for passage_index in range(passage_count):
            translated = str(self._safe_get(record.translated_passages, passage_index))
            english = str(self._safe_get(record.english_passages, passage_index))
            selected = bool(int(self._safe_get(record.selected, passage_index, default=0)))
            text = translated or english
            if not text.strip():
                continue

            parent = ParentDocument(
                parent_id=stable_id(record.record_id, passage_index, "parent"),
                record_id=record.record_id,
                passage_index=passage_index,
                language=record.language,
                query=record.query,
                answer=record.answer,
                translated_text=translated,
                english_text=english,
                selected=selected,
                metadata=record.metadata,
            )
            parents.append(parent)
            chunks.extend(self._chunk_parent(parent))

        return tuple(parents), tuple(chunks)

    def _chunk_parent(self, parent: ParentDocument) -> list[Chunk]:
        full_text = parent.translated_text or parent.english_text
        sentence_chunks = self._semantic_chunks(full_text)
        output: list[Chunk] = []

        for index, (text, start, end, strategy) in enumerate(sentence_chunks):
            chunk_id = stable_id(parent.parent_id, index, strategy)
            output.append(
                Chunk(
                    chunk_id=chunk_id,
                    parent_id=parent.parent_id,
                    text=text,
                    embedding_text=self._embedding_text(parent, text),
                    language=parent.language,
                    selected=parent.selected,
                    strategy=strategy,
                    start_token=start,
                    end_token=end,
                    metadata={
                        "record_id": parent.record_id,
                        "passage_index": parent.passage_index,
                        "query": parent.query,
                    },
                )
            )

        # Second strategy: a parent-granularity "semantic_longdoc" chunk that carries
        # the whole passage as one embedding. Only added when the passage actually
        # split into several child chunks, so short passages do not create a
        # duplicate vector identical to their single child chunk.
        if (
            self.config.emit_longdoc
            and len(sentence_chunks) >= self.config.longdoc_min_children
            and full_text.strip()
        ):
            output.append(
                Chunk(
                    chunk_id=stable_id(parent.parent_id, "semantic_longdoc"),
                    parent_id=parent.parent_id,
                    text=full_text,
                    embedding_text=self._embedding_text(parent, full_text),
                    language=parent.language,
                    selected=parent.selected,
                    strategy="semantic_longdoc",
                    start_token=0,
                    end_token=len(tokens(full_text)),
                    metadata={
                        "record_id": parent.record_id,
                        "passage_index": parent.passage_index,
                        "query": parent.query,
                    },
                )
            )
        return output

    def _semantic_chunks(self, text: str) -> list[tuple[str, int, int, str]]:
        sentences = split_sentences(text)
        max_tokens = self.config.max_child_tokens
        overlap_tokens = self.config.overlap_tokens
        chunks: list[tuple[str, int, int, str]] = []
        current: list[str] = []
        current_start = 0
        token_cursor = 0

        for sentence in sentences:
            sentence_len = len(tokens(sentence))
            if sentence_len > max_tokens:
                if current:
                    chunks.append(self._finish_chunk(current, current_start, "semantic"))
                    token_cursor = chunks[-1][2]
                    current = self._overlap_tail(chunks[-1][0], overlap_tokens)
                    current_start = max(0, token_cursor - len(tokens(" ".join(current))))
                for window_text, window_start, window_end in fixed_windows(
                    sentence,
                    self.config.fallback_child_tokens,
                    overlap_tokens,
                ):
                    chunks.append(
                        (
                            window_text,
                            token_cursor + window_start,
                            token_cursor + window_end,
                            "fallback_fixed",
                        )
                    )
                token_cursor += sentence_len
                continue

            current_len = len(tokens(" ".join(current)))
            if current and current_len + sentence_len > max_tokens:
                chunks.append(self._finish_chunk(current, current_start, "semantic"))
                previous_text, _, previous_end, _ = chunks[-1]
                current = self._overlap_tail(previous_text, overlap_tokens)
                current_start = max(0, previous_end - len(tokens(" ".join(current))))

            if not current:
                current_start = token_cursor
            current.append(sentence)
            token_cursor += sentence_len

        if current:
            chunks.append(self._finish_chunk(current, current_start, "semantic"))

        return chunks

    def _finish_chunk(self, sentences: list[str], start: int, strategy: str) -> tuple[str, int, int, str]:
        text = " ".join(sentences).strip()
        end = start + len(tokens(text))
        return text, start, end, strategy

    def _overlap_tail(self, text: str, overlap_tokens: int) -> list[str]:
        tail = tokens(text)[-overlap_tokens:]
        return [" ".join(tail)] if tail else []

    def _embedding_text(self, parent: ParentDocument, text: str) -> str:
        if not self.config.metadata_aware:
            return text
        selected = "true" if parent.selected else "false"
        return (
            f"Language: {parent.language} | Selected: {selected} | "
            f"Original query: {parent.query} | Content: {text}"
        )

    @staticmethod
    def _safe_get(values: tuple, index: int, default: object = "") -> object:
        return values[index] if index < len(values) else default
