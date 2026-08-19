from __future__ import annotations

import asyncio
import os
import re
from typing import Protocol

from .guardrails import keyword_terms
from .models import RetrievalHit

SENTENCE_RE = re.compile(r"(?<=[.!?।॥؟۔])\s+|\n+")


class BudgetExceeded(Exception):
    """Raised/used to signal the latency budget cannot fund SLM generation."""


def format_slm_input(query: str, passages: list[str], max_chars: int = 1200) -> str:
    """Canonical SLM input string. Used by BOTH training-data construction and
    serving so the model always sees the same distribution."""
    context = " ".join(passage.strip() for passage in passages if passage and passage.strip())
    return f"query: {query.strip()}\ncontext: {context[:max_chars]}"


def build_slm_input(query: str, hits: tuple[RetrievalHit, ...], max_chars: int = 1200) -> str:
    """Serve-time wrapper: pull passage text out of retrieval hits, then format.

    Keeps the serve-time input identical to the fine-tuning input (see
    :func:`format_slm_input` and ``scripts/build_slm_dataset.py``).
    """
    passages = [
        (hit.parent.translated_text if hit.parent else hit.chunk.text) for hit in hits
    ]
    return format_slm_input(query, passages, max_chars)


class AnswerGenerator(Protocol):
    async def generate(self, query: str, hits: tuple[RetrievalHit, ...], max_tokens: int = 60) -> str:
        ...


class ExtractiveAnswerGenerator:
    """Offline answerer that only returns sentences from retrieved context."""

    async def generate(self, query: str, hits: tuple[RetrievalHit, ...], max_tokens: int = 60) -> str:
        await asyncio.sleep(0)
        if not hits:
            return "I do not have enough retrieved context to answer that safely."

        query_terms = keyword_terms(query)
        candidate_sentences: list[tuple[int, str]] = []
        for hit in hits:
            text = hit.parent.translated_text if hit.parent else hit.chunk.text
            for sentence in SENTENCE_RE.split(text):
                sentence = sentence.strip()
                if not sentence:
                    continue
                score = len(keyword_terms(sentence) & query_terms)
                candidate_sentences.append((score, sentence))

        # Sort by relevance to query
        candidate_sentences.sort(key=lambda item: item[0], reverse=True)

        selected: list[str] = []
        seen: set[str] = set()
        total_words = 0
        for score, sentence in candidate_sentences:
            normalized = sentence.lower()
            if normalized in seen:
                continue
            if score > 0 or not selected:
                words = sentence.split()
                if total_words + len(words) <= max_tokens or not selected:
                    selected.append(sentence)
                    seen.add(normalized)
                    total_words += len(words)
                if len(selected) >= 3 or total_words >= max_tokens:
                    break

        if not selected and hits:
            selected = [hits[0].parent.translated_text if hits[0].parent else hits[0].chunk.text]

        combined = " ".join(selected)
        return self._limit_tokens(combined, max_tokens)

    def _limit_tokens(self, text: str, max_tokens: int) -> str:
        words = text.split()
        return " ".join(words[:max_tokens])


class OnnxSeq2SeqGenerator(AnswerGenerator):
    """CPU answer synthesizer backed by a fine-tuned seq2seq SLM exported to ONNX.

    Loads an INT8 ONNX seq2seq model (mT5-small / IndicBART, see
    ``scripts/export_slm_onnx.py``) via optimum and decodes greedily with a small
    ``max_new_tokens`` cap so it fits the CPU generation budget. Budget enforcement
    lives in the pipeline (it skips this generator and uses the extractive fallback
    when too little of the 200ms budget remains); this class stays a plain generator.
    """

    def __init__(
        self,
        model_dir: str | os.PathLike[str],
        *,
        max_new_tokens: int = 32,
        num_threads: int | None = None,
        warmup: bool = True,
    ) -> None:
        try:
            from optimum.onnxruntime import ORTModelForSeq2SeqLM
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - serve-only dependency
            raise RuntimeError(
                "Install optimum[onnxruntime] + transformers to use OnnxSeq2SeqGenerator"
            ) from exc

        threads = num_threads or min(4, os.cpu_count() or 4)
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        except ImportError:  # pragma: no cover
            options = None

        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = ORTModelForSeq2SeqLM.from_pretrained(
            str(model_dir),
            provider="CPUExecutionProvider",
            session_options=options,
        )
        if warmup:
            self._run("query: warmup\ncontext: warmup", 4)

    def _run(self, text: str, max_new_tokens: int) -> str:
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        )
        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()

    async def generate(self, query: str, hits: tuple[RetrievalHit, ...], max_tokens: int = 60) -> str:
        if not hits:
            return "I do not have enough retrieved context to answer that safely."
        text = build_slm_input(query, hits)
        cap = min(self.max_new_tokens, max_tokens) if max_tokens else self.max_new_tokens
        return await asyncio.to_thread(self._run, text, cap)

