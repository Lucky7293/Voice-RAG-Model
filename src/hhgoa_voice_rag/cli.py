from __future__ import annotations

import argparse
import asyncio
import json

from .pipeline import build_offline_pipeline


async def run(query: str) -> None:
    pipeline = build_offline_pipeline()
    result = await pipeline.ask_text(query)
    print(json.dumps(
        {
            "query": result.query,
            "answer": result.answer,
            "allowed": result.allowed,
            "reason": result.reason,
            "total_latency_ms": round(result.total_latency_ms, 3),
            "timings_ms": {key: round(value, 3) for key, value in result.timings_ms.items()},
        },
        indent=2,
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline HHGOA voice RAG harness.")
    parser.add_argument("query", help="Text query to run through the RAG pipeline")
    args = parser.parse_args()
    asyncio.run(run(args.query))


if __name__ == "__main__":
    main()

