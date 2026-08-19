import unittest

from hhgoa_voice_rag.pipeline import build_offline_pipeline


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_pipeline_returns_grounded_answer(self):
        pipeline = build_offline_pipeline()
        result = await pipeline.ask_text("What does a RAG system do before answering?")

        self.assertTrue(result.allowed)
        self.assertIn("context", result.answer.lower())
        self.assertGreaterEqual(len(result.hits), 1)
        self.assertGreaterEqual(result.total_latency_ms, 0)

    async def test_text_pipeline_refuses_off_topic(self):
        pipeline = build_offline_pipeline()
        result = await pipeline.ask_text("Who will win the election?")

        self.assertFalse(result.allowed)
        self.assertEqual(result.reason, "off_topic")
        self.assertEqual(len(result.hits), 0)

    async def test_voice_pipeline_uses_offline_stt(self):
        pipeline = build_offline_pipeline()
        result = await pipeline.ask_voice(b"Why are guardrails useful?")

        self.assertTrue(result.allowed)
        self.assertEqual(result.metadata["stt_provider"], "offline-text")


if __name__ == "__main__":
    unittest.main()

