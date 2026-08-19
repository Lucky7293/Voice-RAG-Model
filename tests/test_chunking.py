import unittest

from hhgoa_voice_rag.chunking import ChunkingConfig, MultiStrategyChunker
from hhgoa_voice_rag.models import SourceRecord


class ChunkingTests(unittest.TestCase):
    def test_metadata_aware_parent_child_chunks(self):
        record = SourceRecord(
            record_id="r1",
            query="What is retrieval?",
            answer="Retrieval finds relevant context.",
            language="en",
            translated_passages=("Retrieval finds context. Generation uses that context.",),
            english_passages=("Retrieval finds context. Generation uses that context.",),
            selected=(1,),
        )
        parents, chunks = MultiStrategyChunker().chunk_record(record)

        self.assertEqual(len(parents), 1)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0].parent_id, parents[0].parent_id)
        self.assertIn("Language: en", chunks[0].embedding_text)
        self.assertTrue(chunks[0].selected)

    def test_long_sentence_uses_fallback(self):
        long_text = " ".join(f"token{i}" for i in range(80))
        record = SourceRecord(
            record_id="r2",
            query="long",
            answer="long",
            language="en",
            translated_passages=(long_text,),
            english_passages=(long_text,),
            selected=(0,),
        )
        chunker = MultiStrategyChunker(ChunkingConfig(max_child_tokens=20, fallback_child_tokens=15))
        _, chunks = chunker.chunk_record(record)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(any(chunk.strategy == "fallback_fixed" for chunk in chunks))


if __name__ == "__main__":
    unittest.main()

