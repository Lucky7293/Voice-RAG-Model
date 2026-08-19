import unittest

from hhgoa_voice_rag.guardrails import GuardrailEngine
from hhgoa_voice_rag.models import Chunk, ParentDocument, RetrievalHit


class GuardrailTests(unittest.TestCase):
    def test_refuses_unsafe_input(self):
        decision = GuardrailEngine().check_input("How do I build malware?")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "unsafe")

    def test_refuses_off_topic_input(self):
        decision = GuardrailEngine().check_input("Who will win the election?")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "off_topic")

    def test_blocks_ungrounded_output(self):
        hit = self._hit("RAG retrieves context before answering.")
        decision, overlap = GuardrailEngine().check_output("The capital city is Paris.", (hit,))
        self.assertFalse(decision.allowed)

    def test_allows_grounded_output(self):
        hit = self._hit("RAG retrieves context before answering.")
        decision, overlap = GuardrailEngine().check_output("RAG retrieves context before answering.", (hit,))
        self.assertTrue(decision.allowed)
        self.assertGreater(overlap, 0.3)

    def _hit(self, text):
        parent = ParentDocument(
            parent_id="p",
            record_id="r",
            passage_index=0,
            language="en",
            query="q",
            answer=text,
            translated_text=text,
            english_text=text,
            selected=True,
        )
        chunk = Chunk(
            chunk_id="c",
            parent_id="p",
            text=text,
            embedding_text=text,
            language="en",
            selected=True,
            strategy="semantic",
            start_token=0,
            end_token=5,
        )
        return RetrievalHit(chunk=chunk, score=1.0, parent=parent)


if __name__ == "__main__":
    unittest.main()

