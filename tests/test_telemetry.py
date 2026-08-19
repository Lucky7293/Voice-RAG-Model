import unittest

from hhgoa_voice_rag.telemetry import latency_summary, percentile_nearest_rank


class TelemetryTests(unittest.TestCase):
    def test_nearest_rank_percentiles(self):
        values = [10, 20, 30, 40, 50]
        self.assertEqual(percentile_nearest_rank(values, 50), 30)
        self.assertEqual(percentile_nearest_rank(values, 70), 40)
        self.assertEqual(percentile_nearest_rank(values, 100), 50)

    def test_latency_summary(self):
        summary = latency_summary([1.0, 2.0, 3.0])
        self.assertEqual(summary["p50_ms"], 2.0)
        self.assertEqual(summary["p70_ms"], 3.0)
        self.assertEqual(summary["p100_ms"], 3.0)


if __name__ == "__main__":
    unittest.main()

