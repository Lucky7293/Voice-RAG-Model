from __future__ import annotations
import os

from .pipeline import build_production_pipeline, build_offline_pipeline
from .llm import ExtractiveAnswerGenerator


from fastapi import FastAPI, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

class TextRequest(BaseModel):
    query: str
    language: str | None = None
    generator: str | None = None

def create_app():

    app = FastAPI(title="HHGOA Voice RAG")
    
    # Try the production pipeline (e5-ONNX + FAISS + SLM + Sarvam); fall back to
    # the fully offline pipeline if models/indexes/keys are unavailable.
    try:
        pipeline = build_production_pipeline()
    except Exception as e:
        print(f"Warning: Falling back to completely offline pipeline due to error: {e}")
        pipeline = build_offline_pipeline()

    # Mount static files
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    os.makedirs(static_dir, exist_ok=True)
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.on_event("startup")
    async def startup_warmup():
        try:
            for text in ("what is sound", "ध्वनि क्या है?", "भूकंप"):
                qv = pipeline.embedder.embed_one(text)
                for s in pipeline.stores_by_language.values():
                    s.query(qv, 3)
            # Warm up SLM model if present
            if pipeline.generator and not isinstance(pipeline.generator, ExtractiveAnswerGenerator):
                await pipeline.ask_text("what is sound", generator_mode="slm")
            print("Production pipeline warm-up complete (Embedder + FAISS + SLM).")
        except Exception as e:
            print(f"Warmup notice: {e}")

    @app.get("/")
    async def index():
        return RedirectResponse(url="/static/index.html")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask_text")
    async def ask_text(request: TextRequest) -> dict[str, object]:
        result = await pipeline.ask_text(
            request.query,
            language=request.language,
            generator_mode=request.generator,
        )
        return _serialize_result(result)

    @app.post("/ask_voice")
    async def ask_voice(file: UploadFile) -> dict[str, object]:
        audio_bytes = await file.read()
        result = await pipeline.ask_voice(audio_bytes)
        return _serialize_result(result)

    return app


def _serialize_result(result) -> dict[str, object]:
    metadata = result.metadata or {}
    return {
        "query": result.query,
        "answer": result.answer,
        "allowed": result.allowed,
        "reason": result.reason,
        "language": metadata.get("language"),
        "stt_provider": metadata.get("stt_provider"),
        "cache_hit": bool(metadata.get("cache_hit", False)),
        "total_latency_ms": result.total_latency_ms,
        "timings_ms": result.timings_ms,
        "metadata": metadata,
        "hits": [
            {
                "score": hit.score,
                "chunk_id": hit.chunk.chunk_id,
                "parent_id": hit.chunk.parent_id,
                "selected": hit.chunk.selected,
                "strategy": hit.chunk.strategy,
                "language": hit.chunk.language,
                "chunk_text": hit.chunk.text,
                "source_query": hit.parent.query if hit.parent else None,
                "source_answer": hit.parent.answer if hit.parent else None,
            }
            for hit in result.hits
        ],
    }


app = create_app()

