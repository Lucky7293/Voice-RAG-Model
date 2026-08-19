"""Verify provider wiring initializes without requiring live credentials or models.

Checks that the Sarvam STT adapter constructs, the extractive fallback generates,
and reports whether the heavy serve dependencies (onnxruntime / optimum /
transformers / faiss) are importable so the ONNX embedder + SLM can run.

    python scripts/verify_apis.py
"""
import asyncio
import importlib.util
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from hhgoa_voice_rag.llm import ExtractiveAnswerGenerator
from hhgoa_voice_rag.models import Chunk, ParentDocument, RetrievalHit
from hhgoa_voice_rag.stt import SarvamStreamingSTT


def _dummy_hit() -> RetrievalHit:
    parent = ParentDocument(
        parent_id="p1", record_id="r1", passage_index=0, language="en",
        query="q", answer="a", translated_text="A RAG system retrieves context first.",
        english_text="A RAG system retrieves context first.", selected=True,
    )
    chunk = Chunk(
        chunk_id="c1", parent_id="p1", text="A RAG system retrieves context first.",
        embedding_text="A RAG system retrieves context first.", language="en",
        selected=True, strategy="semantic", start_token=0, end_token=7,
    )
    return RetrievalHit(chunk=chunk, score=1.0, parent=parent)


async def main() -> None:
    print("== Sarvam STT ==")
    try:
        stt = SarvamStreamingSTT(api_key="dummy_key")
        print(f"  initialized OK (model={stt.model}, endpoint={stt.endpoint})")
    except Exception as exc:
        print(f"  init error: {exc}")

    print("\n== Extractive fallback generator ==")
    answer = await ExtractiveAnswerGenerator().generate("What does a RAG system do?", (_dummy_hit(),))
    print(f"  answer: {answer!r}")

    print("\n== Heavy serve dependencies (needed for E5 ONNX + SLM) ==")
    for module in ("numpy", "onnxruntime", "transformers", "optimum.onnxruntime", "faiss"):
        try:
            available = importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:
            # Parent package missing (e.g. optimum absent for optimum.onnxruntime).
            available = False
        print(f"  {module:22s} {'available' if available else 'MISSING'}")

    print("\nverify_apis done. (SLM/e5 require the exported ONNX models to actually run.)")


if __name__ == "__main__":
    asyncio.run(main())
