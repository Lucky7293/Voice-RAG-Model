import tempfile
import unittest

try:
    import faiss  # noqa: F401
    import numpy as np

    HAS_FAISS = True
except ImportError:  # pragma: no cover - offline env without faiss
    HAS_FAISS = False

from hhgoa_voice_rag.chunking import MultiStrategyChunker
from hhgoa_voice_rag.embeddings import HashingEmbedder
from hhgoa_voice_rag.ingest import demo_records


@unittest.skipUnless(HAS_FAISS, "faiss-cpu not installed")
class FaissHnswVectorStoreTests(unittest.TestCase):
    def _build(self):
        from hhgoa_voice_rag.vector_store import FaissHnswVectorStore

        embedder = HashingEmbedder()
        chunker = MultiStrategyChunker()
        store = FaissHnswVectorStore()
        for record in demo_records():
            parents, chunks = chunker.chunk_record(record)
            vectors = np.array(
                [embedder.embed_one(chunk.embedding_text) for chunk in chunks],
                dtype="float32",
            )
            store.add_embedded(parents, chunks, vectors)
        return embedder, store

    def test_build_and_query_ranks_relevant_passage_first(self):
        embedder, store = self._build()
        self.assertGreaterEqual(len(store), 3)

        query = embedder.embed_one("What does a RAG system do before answering?")
        hits = store.query(query, top_k=3)

        self.assertGreaterEqual(len(hits), 1)
        self.assertIn("retrieval", hits[0].chunk.text.lower())
        # parent-merge => one hit per parent
        parent_ids = [hit.chunk.parent_id for hit in hits]
        self.assertEqual(len(parent_ids), len(set(parent_ids)))

    def test_save_load_round_trip_preserves_metadata(self):
        from hhgoa_voice_rag.vector_store import FaissHnswVectorStore

        embedder, store = self._build()
        query = embedder.embed_one("How is latency measured?")
        before = store.query(query, top_k=3)

        with tempfile.TemporaryDirectory() as directory:
            store.save(directory)
            reloaded = FaissHnswVectorStore.load(directory)

        after = reloaded.query(query, top_k=3)
        self.assertEqual(len(reloaded), len(store))
        self.assertEqual(after[0].chunk.parent_id, before[0].chunk.parent_id)
        self.assertAlmostEqual(after[0].score, before[0].score, places=4)
        self.assertIsNotNone(after[0].parent)
        self.assertTrue(after[0].parent.answer)


if __name__ == "__main__":
    unittest.main()
