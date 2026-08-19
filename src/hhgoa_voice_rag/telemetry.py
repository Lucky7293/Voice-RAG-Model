from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


def now_ns() -> int:
    return time.perf_counter_ns()


def ns_to_ms(value: int) -> float:
    return value / 1_000_000.0


@dataclass
class RunTimer:
    start_ns: int = field(default_factory=now_ns)
    marks: dict[str, int] = field(default_factory=dict)

    def mark(self, name: str) -> None:
        self.marks[name] = now_ns()

    def elapsed_ms(self) -> float:
        return ns_to_ms(now_ns() - self.start_ns)

    def since_start_ms(self, name: str) -> float:
        return ns_to_ms(self.marks[name] - self.start_ns)

    def stage_deltas_ms(self) -> dict[str, float]:
        ordered = [("start", self.start_ns), *sorted(self.marks.items(), key=lambda item: item[1])]
        deltas: dict[str, float] = {}
        for (left_name, left_ns), (right_name, right_ns) in zip(ordered, ordered[1:]):
            duration = ns_to_ms(right_ns - left_ns)
            deltas[f"{left_name}->{right_name}"] = duration
            deltas[right_name] = duration

        # Friendly stage aliases
        if "t1_stt_final" in self.marks:
            deltas["stt"] = deltas.get("t1_stt_final", 0.0)
        if "t2_input_guardrail_and_embedding" in self.marks:
            deltas["embed"] = deltas.get("t2_input_guardrail_and_embedding", 0.0)
        if "t3_retrieval" in self.marks:
            deltas["retrieval"] = deltas.get("t3_retrieval", 0.0)
        if "t5_first_token_or_offline_answer" in self.marks:
            deltas["generation"] = deltas.get("t5_first_token_or_offline_answer", 0.0)
        if "t6_output_guardrail" in self.marks:
            deltas["grounding"] = deltas.get("t6_output_guardrail", 0.0)

        return deltas


def percentile_nearest_rank(values: Iterable[float], percentile: int) -> float:
    sorted_values = sorted(values)
    if not sorted_values:
        raise ValueError("Cannot calculate percentile for empty values")
    if percentile < 0 or percentile > 100:
        raise ValueError("Percentile must be between 0 and 100")
    if percentile == 0:
        return sorted_values[0]
    rank = math.ceil((percentile / 100.0) * len(sorted_values))
    return sorted_values[min(rank - 1, len(sorted_values) - 1)]


def latency_summary(latencies_ms: Iterable[float]) -> dict[str, float]:
    values = list(latencies_ms)
    return {
        "p50_ms": percentile_nearest_rank(values, 50),
        "p70_ms": percentile_nearest_rank(values, 70),
        "p100_ms": percentile_nearest_rank(values, 100),
        "count": float(len(values)),
    }


class TelemetryStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    timings_json TEXT NOT NULL,
                    created_at_ns INTEGER NOT NULL
                )
                """
            )

    def record(self, query: str, total_latency_ms: float, timings_ms: dict[str, float]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runs(query, total_latency_ms, timings_json, created_at_ns) VALUES (?, ?, ?, ?)",
                (query, total_latency_ms, json.dumps(timings_ms, sort_keys=True), now_ns()),
            )

    def all_latencies(self) -> list[float]:
        with self._connect() as conn:
            rows = conn.execute("SELECT total_latency_ms FROM runs ORDER BY id").fetchall()
        return [float(row[0]) for row in rows]

