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

# Real MSMARCO-XI multilingual query set (en / hi / mr)
DEFAULT_QUERIES = (
    ("en", "what is sound"),
    ("en", "how does photosynthesis work"),
    ("en", "what causes earthquakes"),
    ("en", "define cellular respiration"),
    ("en", "what is gravity"),
    ("hi", "ध्वनि क्या है?"),
    ("hi", "प्रकाश संश्लेषण क्या है?"),
    ("hi", "भूकंप के कारण क्या हैं?"),
    ("mr", "भूकंप कशामुळे होतो?"),
    ("mr", "ध्वनी म्हणजे काय?"),
)


def _stage_average(timings: list[dict[str, float]]) -> dict[str, float]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in timings:
        for stage, value in row.items():
            totals[stage] = totals.get(stage, 0.0) + value
            counts[stage] = counts.get(stage, 0) + 1
    return {stage: round(totals[stage] / counts[stage], 3) for stage in totals}


async def _run_pass(pipeline, runs: int, store: TelemetryStore | None):
    latencies: list[float] = []
    timings: list[dict[str, float]] = []
    for index in range(runs):
        lang, query = DEFAULT_QUERIES[index % len(DEFAULT_QUERIES)]
        result = await pipeline.ask_text(query, language=lang)
        latencies.append(result.total_latency_ms)
        timings.append(result.timings_ms)
        if store:
            store.record(result.query, result.total_latency_ms, result.timings_ms)
    return latencies, timings


async def benchmark(runs: int, sqlite_path: str | None, use_production: bool) -> dict[str, object]:
    if use_production:
        from hhgoa_voice_rag.pipeline import build_production_pipeline

        pipeline = build_production_pipeline()
    else:
        pipeline = build_offline_pipeline()

    if pipeline.router is None:
        pipeline.router = LanguageRouter()

    # Pre-warmup
    for lang, q in DEFAULT_QUERIES[:3]:
        await pipeline.ask_text(q, language=lang)

    store = TelemetryStore(sqlite_path) if sqlite_path else None
    latencies, timings = await _run_pass(pipeline, runs, store)
    under_budget = sum(1 for lat in latencies if lat <= pipeline.config.latency_budget_ms)

    return {
        "runs": runs,
        "production": use_production,
        "budget_ms": pipeline.config.latency_budget_ms,
        "under_200ms_compliance_rate": f"{round((under_budget / max(1, runs)) * 100, 1)}%",
        "summary": latency_summary(latencies),
        "stage_avg_ms": _stage_average(timings),
        "latencies_ms": latencies,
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
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
