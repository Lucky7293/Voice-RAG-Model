"""Local verification of the FAISS retrieval stack (no GPU, no downloads).

Builds a small HNSW index from the built-in demo records with the deterministic
HashingEmbedder, exercises save/load round-trip, and prints ranked retrieval —
the real FaissHnswVectorStore code path that serving uses.

    python scripts/verify_ingest.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np

from hhgoa_voice_rag.chunking import MultiStrategyChunker
from hhgoa_voice_rag.embeddings import HashingEmbedder
from hhgoa_voice_rag.ingest import demo_records
from hhgoa_voice_rag.vector_store import FaissHnswVectorStore


def main() -> None:
    embedder = HashingEmbedder()
    chunker = MultiStrategyChunker()

    parents, chunks = [], []
    for record in demo_records():
        record_parents, record_chunks = chunker.chunk_record(record)
        parents.extend(record_parents)
        chunks.extend(record_chunks)
    print(f"Chunked demo corpus: {len(parents)} parents, {len(chunks)} chunks.")

    vectors = np.asarray([embedder.embed_one(chunk.embedding_text) for chunk in chunks], dtype="float32")
    store = FaissHnswVectorStore()
    store.add_embedded(tuple(parents), tuple(chunks), vectors)
    print(f"Built FAISS IndexHNSWFlat with {len(store)} vectors.")

    with tempfile.TemporaryDirectory() as tmp:
        store.save(tmp)
        reloaded = FaissHnswVectorStore.load(tmp)
        assert len(reloaded) == len(store), "save/load lost chunks"
        print(f"Save/load round-trip OK ({len(reloaded)} chunks).")

        query = "What does a RAG system do before answering?"
        hits = reloaded.query(embedder.embed_one(query), top_k=3)
        print(f"\nQuery: {query!r}")
        for rank, hit in enumerate(hits, 1):
            print(f"  [{rank}] score={hit.score:.4f} strategy={hit.chunk.strategy}")
            print(f"      {hit.chunk.text[:100]}")

    print("\nverify_ingest OK.")


if __name__ == "__main__":
    main()
