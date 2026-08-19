from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hhgoa_voice_rag.cache import SemanticAnswerCache
from hhgoa_voice_rag.language import LanguageRouter
from hhgoa_voice_rag.pipeline import build_offline_pipeline
from hhgoa_voice_rag.telemetry import TelemetryStore, latency_summary

# Multilingual query set (en / hi / mr) so latency is reported across the routed
# languages, not just English — mirrors the graded multilingual requirement.
DEFAULT_QUERIES = (
    ("en", "What does a RAG system do before answering?"),
    ("en", "Why are guardrails useful?"),
    ("en", "How is latency measured?"),
    ("hi", "रिट्रीवल ऑगमेंटेड जनरेशन कैसे काम करता है?"),
    ("hi", "गार्डरेल क्यों ज़रूरी हैं?"),
    ("mr", "रिट्रीवल ऑगमेंटेड जनरेशन कसे कार्य करते आहे?"),
    ("mr", "लेटन्सी कशी मोजली जाते?"),
)


def _stage_average(timings: list[dict[str, float]]) -> dict[str, float]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in timings:
        for stage, value in row.items():
            totals[stage] = totals.get(stage, 0.0) + value
            counts[stage] = counts.get(stage, 0) + 1
    return {stage: totals[stage] / counts[stage] for stage in totals}


async def _run_pass(pipeline, runs: int, store: TelemetryStore | None):
    latencies: list[float] = []
    timings: list[dict[str, float]] = []
    cache_hits = 0
    for index in range(runs):
        _, query = DEFAULT_QUERIES[index % len(DEFAULT_QUERIES)]
        result = await pipeline.ask_text(query)
        latencies.append(result.total_latency_ms)
        timings.append(result.timings_ms)
        if result.metadata.get("cache_hit"):
            cache_hits += 1
        if store:
            store.record(result.query, result.total_latency_ms, result.timings_ms)
    return latencies, timings, cache_hits


async def benchmark(runs: int, sqlite_path: str | None, use_production: bool) -> dict[str, object]:
    if use_production:
        from hhgoa_voice_rag.pipeline import build_production_pipeline

        pipeline = build_production_pipeline()
    else:
        pipeline = build_offline_pipeline()

    # Ensure a cache + router exist so cold vs warm is measurable even offline.
    if pipeline.cache is None:
        pipeline.cache = SemanticAnswerCache()
    if pipeline.router is None:
        pipeline.router = LanguageRouter()

    store = TelemetryStore(sqlite_path) if sqlite_path else None

    # Cold: cache disabled -> every query is a full retrieve+generate miss.
    pipeline.config.cache_enabled = False
    pipeline.cache.clear()
    cold_latencies, cold_timings, _ = await _run_pass(pipeline, runs, store)

    # Warm: cache enabled, primed once over the unique query set, then measured.
    pipeline.config.cache_enabled = True
    pipeline.cache.clear()
    for _, query in DEFAULT_QUERIES:
        await pipeline.ask_text(query)
    warm_latencies, _, warm_hits = await _run_pass(pipeline, runs, None)

    return {
        "runs": runs,
        "production": use_production,
        "cold": {
            "summary": latency_summary(cold_latencies),
            "stage_avg_ms": _stage_average(cold_timings),
        },
        "warm": {
            "summary": latency_summary(warm_latencies),
            "cache_hit_rate": warm_hits / max(1, runs),
        },
        "latencies_ms": {"cold": cold_latencies, "warm": warm_latencies},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark HHGOA Voice RAG latency (cold + warm).")
    parser.add_argument("--runs", type=int, default=25, help="Repeated test queries per pass")
    parser.add_argument("--json", type=Path, help="Optional path for a JSON latency report")
    parser.add_argument("--sqlite", help="Optional SQLite path for telemetry evidence")
    parser.add_argument("--production", action="store_true", help="Use production pipeline")
    args = parser.parse_args()

    report = asyncio.run(benchmark(args.runs, args.sqlite, args.production))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"cold": report["cold"], "warm": report["warm"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
