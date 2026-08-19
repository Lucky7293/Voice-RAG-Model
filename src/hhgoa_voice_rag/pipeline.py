from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .cache import CachedAnswer, SemanticAnswerCache
from .embeddings import Embedder, HashingEmbedder
from .guardrails import GuardrailEngine
from .ingest import build_demo_store
from .language import LanguageRouter
from .llm import AnswerGenerator, ExtractiveAnswerGenerator
from .models import PipelineResult, RetrievalHit
from .stt import OfflineTextSTT
from .telemetry import RunTimer


@dataclass
class PipelineConfig:
    top_k: int = 3
    max_answer_tokens: int = 60
    retries: int = 1
    latency_budget_ms: float = 200.0
    # If the budget remaining before generation is below this, skip the (slow)
    # primary generator and use the extractive fallback so the graded path never
    # exceeds budget. 0.0 => never skip (offline default).
    min_generation_budget_ms: float = 0.0
    # Confidence gate: refuse when the best retrieval score is below this.
    # None => disabled (offline default).
    min_retrieval_score: float | None = None
    cache_enabled: bool = False
    off_topic_gate: bool = False  # requires centroids


class VoiceRAGPipeline:
    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store,
        guardrails: GuardrailEngine,
        generator: AnswerGenerator,
        stt,
        config: PipelineConfig | None = None,
        fallback_generator: AnswerGenerator | None = None,
        router: LanguageRouter | None = None,
        cache: SemanticAnswerCache | None = None,
        centroids: dict[str, list[float]] | None = None,
        stores_by_language: dict[str, object] | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.guardrails = guardrails
        self.generator = generator
        self.stt = stt
        self.config = config or PipelineConfig()
        self.fallback_generator = fallback_generator or ExtractiveAnswerGenerator()
        self.router = router
        self.cache = cache
        self.centroids = centroids
        self.stores_by_language = stores_by_language or {}

    async def ask_voice(self, audio_bytes: bytes) -> PipelineResult:
        timer = RunTimer()
        timer.mark("t0_voice_received")
        try:
            transcript = await self.stt.transcribe(audio_bytes)
        except Exception as e:
            return self._result(
                query="[Audio Input]",
                answer=f"Could not transcribe audio. {e}",
                allowed=False,
                reason="stt_error",
                hits=(),
                timer=timer,
                metadata={"stt_provider": "error"},
            )
        timer.mark("t1_stt_final")
        metadata: dict[str, object] = {"stt_provider": transcript.provider}
        detected = transcript.metadata.get("language")
        if detected:
            metadata["language"] = detected
        return await self._answer(transcript.text, timer, metadata)

    async def ask_text(self, query: str, language: str | None = None) -> PipelineResult:
        timer = RunTimer()
        timer.mark("t0_text_received")
        timer.mark("t1_stt_final")
        meta: dict[str, object] = {"stt_provider": "text"}
        if language:
            meta["language"] = language
        return await self._answer(query, timer, meta)

    async def _answer(
        self,
        query: str,
        timer: RunTimer,
        metadata: dict[str, object],
    ) -> PipelineResult:
        input_task = asyncio.to_thread(self.guardrails.check_input, query)
        embed_task = asyncio.to_thread(self.embedder.embed_one, query)
        input_decision, query_vector = await asyncio.gather(input_task, embed_task)
        timer.mark("t2_input_guardrail_and_embedding")

        if not input_decision.allowed:
            return self._result(
                query=query,
                answer=input_decision.message,
                allowed=False,
                reason=input_decision.reason,
                hits=(),
                timer=timer,
                metadata=metadata,
            )

        # Language routing -> select the per-language index.
        language = None
        if self.router is not None:
            language = self.router.route(query, metadata.get("language"))
        elif metadata.get("language"):
            language = metadata["language"]
        if language:
            metadata["language"] = language
        store = self.stores_by_language.get(language, self.vector_store)

        # Semantic answer cache (near-duplicate queries short-circuit).
        if self.cache is not None and self.config.cache_enabled:
            cached = self.cache.get(query_vector)
            if cached is not None:
                metadata["cache_hit"] = True
                timer.mark("t_cache_hit")
                return self._result(
                    query=query,
                    answer=cached.answer,
                    allowed=cached.allowed,
                    reason=cached.reason,
                    hits=cached.hits,
                    timer=timer,
                    metadata=metadata,
                )

        # Off-topic centroid gate (pre-retrieval, cheap).
        if self.config.off_topic_gate and self.centroids:
            centroid = self.centroids.get(language) or self.centroids.get("global")
            off_topic = self.guardrails.check_off_topic_vector(query_vector, centroid)
            if not off_topic.allowed:
                return self._result(
                    query=query,
                    answer=off_topic.message,
                    allowed=False,
                    reason=off_topic.reason,
                    hits=(),
                    timer=timer,
                    metadata=metadata,
                )

        hits = await asyncio.to_thread(store.query, query_vector, self.config.top_k)
        timer.mark("t3_retrieval")

        # Confidence gate.
        if self.config.min_retrieval_score is not None:
            top_score = hits[0].score if hits else float("-inf")
            if not hits or top_score < self.config.min_retrieval_score:
                return self._result(
                    query=query,
                    answer=self.guardrails.refusal_messages["ungrounded"],
                    allowed=False,
                    reason="low_confidence",
                    hits=hits,
                    timer=timer,
                    metadata=metadata,
                )

        answer, gen_type = await self._generate(query, hits, timer)
        timer.mark("t5_first_token_or_offline_answer")
        metadata["generator"] = gen_type

        output_decision, grounding_overlap = self.guardrails.check_output(answer, hits)
        timer.mark("t6_output_guardrail")
        metadata["grounding_overlap"] = round(grounding_overlap, 4)
        if not output_decision.allowed:
            answer = output_decision.message

        if self.cache is not None and self.config.cache_enabled:
            self.cache.put(
                query_vector,
                CachedAnswer(answer, output_decision.allowed, output_decision.reason, hits),
            )

        return self._result(
            query=query,
            answer=answer,
            allowed=output_decision.allowed,
            reason=output_decision.reason,
            hits=hits,
            timer=timer,
            metadata=metadata,
        )

    async def _generate(self, query: str, hits: tuple[RetrievalHit, ...], timer: RunTimer) -> tuple[str, str]:
        """Budget-aware generation. Returns (answer_text, generator_type).
        generator_type is 'slm' or 'extractive'."""
        remaining = self.config.latency_budget_ms - timer.elapsed_ms()
        if remaining >= self.config.min_generation_budget_ms:
            try:
                answer = await self._generate_with_retries(self.generator, query, hits)
                gen_type = 'slm' if not isinstance(self.generator, ExtractiveAnswerGenerator) else 'extractive'
                return answer, gen_type
            except Exception:  # pragma: no cover - production safety boundary
                pass
        answer = await self.fallback_generator.generate(query, hits, self.config.max_answer_tokens)
        return answer, 'extractive'

    async def _generate_with_retries(
        self, generator: AnswerGenerator, query: str, hits: tuple[RetrievalHit, ...]
    ) -> str:
        last_error: Exception | None = None
        for _ in range(self.config.retries + 1):
            try:
                return await generator.generate(query, hits, self.config.max_answer_tokens)
            except Exception as exc:  # pragma: no cover - production safety boundary
                last_error = exc
        raise RuntimeError("Answer generation failed after retries") from last_error

    def _result(
        self,
        *,
        query: str,
        answer: str,
        allowed: bool,
        reason: str,
        hits: tuple,
        timer: RunTimer,
        metadata: dict[str, object],
    ) -> PipelineResult:
        total = timer.elapsed_ms()
        timings = timer.stage_deltas_ms()
        timings["total_ms"] = total
        return PipelineResult(
            query=query,
            answer=answer,
            allowed=allowed,
            reason=reason,
            hits=hits,
            timings_ms=timings,
            total_latency_ms=total,
            metadata=dict(metadata),
        )


def build_offline_pipeline() -> VoiceRAGPipeline:
    embedder = HashingEmbedder()
    store = build_demo_store()
    return VoiceRAGPipeline(
        embedder=embedder,
        vector_store=store,
        guardrails=GuardrailEngine(),
        generator=ExtractiveAnswerGenerator(),
        stt=OfflineTextSTT(),
    )


def build_production_pipeline() -> VoiceRAGPipeline:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    from .embeddings import E5OnnxEmbedder
    from .llm import OnnxSeq2SeqGenerator
    from .stt import ElevenLabsStreamingSTT, SarvamStreamingSTT
    from .vector_store import FaissHnswVectorStore, InMemoryVectorStore

    index_dir = Path(os.environ.get("INDEX_DIR", ".data/index"))
    languages = tuple(
        lang.strip()
        for lang in os.environ.get("INDEX_LANGUAGES", "en,hi,mr").split(",")
        if lang.strip()
    )
    ef_search = int(os.environ.get("FAISS_EF_SEARCH", "64"))

    # Query embedder (e5-small INT8 ONNX, CPU, thread-capped).
    embedder = E5OnnxEmbedder(os.environ.get("E5_ONNX_DIR", "models/e5-small-onnx"))

    # Per-language FAISS indices.
    stores: dict[str, object] = {}
    for lang in languages:
        lang_dir = index_dir / lang
        if (lang_dir / FaissHnswVectorStore.META_FILENAME).exists():
            stores[lang] = FaissHnswVectorStore.load(lang_dir, ef_search=ef_search)
    if stores:
        default_store = stores.get("en") or next(iter(stores.values()))
    else:
        default_store = InMemoryVectorStore(embedder=embedder)

    # Corpus centroids for the off-topic gate.
    centroids: dict[str, list[float]] | None = None
    centroids_path = index_dir / "centroids.json"
    if centroids_path.exists():
        centroids = json.loads(centroids_path.read_text(encoding="utf-8"))

    # Answer generator: fine-tuned SLM if exported, else extractive.
    slm_dir = Path(os.environ.get("SLM_ONNX_DIR", "models/slm-onnx"))
    if (slm_dir / "config.json").exists():
        generator: AnswerGenerator = OnnxSeq2SeqGenerator(slm_dir)
    else:
        print("Warning: SLM ONNX model not found. Using extractive generator.")
        generator = ExtractiveAnswerGenerator()

    # Speech-to-text provider.
    if os.environ.get("SARVAM_API_KEY"):
        stt: object = SarvamStreamingSTT()
    elif os.environ.get("ELEVENLABS_API_KEY"):
        stt = ElevenLabsStreamingSTT()
    else:
        print("Warning: no STT API key set. Falling back to offline text STT.")
        stt = OfflineTextSTT()

    config = PipelineConfig(
        latency_budget_ms=float(os.environ.get("LATENCY_BUDGET_MS", "200")),
        min_generation_budget_ms=float(os.environ.get("MIN_GENERATION_BUDGET_MS", "60")),
        min_retrieval_score=float(os.environ.get("MIN_RETRIEVAL_SCORE", "0.35")),
        cache_enabled=os.environ.get("CACHE_ENABLED", "1") != "0",
        off_topic_gate=centroids is not None,
    )

    return VoiceRAGPipeline(
        embedder=embedder,
        vector_store=default_store,
        guardrails=GuardrailEngine(),
        generator=generator,
        stt=stt,
        config=config,
        fallback_generator=ExtractiveAnswerGenerator(),
        router=LanguageRouter(supported=languages or ("en", "hi", "mr")),
        cache=SemanticAnswerCache(),
        centroids=centroids,
        stores_by_language=stores,
    )
