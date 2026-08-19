"""Retrieval-accuracy evaluation: recall@k, MRR, nDCG@k per language.

The two deployed competitors report *no* retrieval accuracy at all — this is our
evidence. To get reproducible relevance labels without external qrels, we build a
labeled index from a held-out MSMARCO-XI slice: each record contributes its
passages, and a retrieved passage is *relevant* to a query iff it is that query's
own ``is_selected`` gold passage (same ``record_id`` + selected).

    python scripts/eval_retrieval.py --langs en,hi,mr --num-queries 500 --k 5

Use ``--embedder onnx`` (serve embedder) for headline numbers, or ``--embedder
hashing`` for a dependency-free smoke test.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hhgoa_voice_rag.chunking import MultiStrategyChunker
from hhgoa_voice_rag.ingest import demo_records, iter_msmarco_records
from hhgoa_voice_rag.vector_store import FaissHnswVectorStore


def build_embedder(kind: str, onnx_dir: str):
    if kind == "onnx":
        from hhgoa_voice_rag.embeddings import E5OnnxEmbedder

        return E5OnnxEmbedder(onnx_dir)
    from hhgoa_voice_rag.embeddings import HashingEmbedder

    return HashingEmbedder()


def embed_passages(embedder, texts: list[str]):
    import numpy as np

    if hasattr(embedder, "embed_passages"):
        return np.asarray(embedder.embed_passages(texts), dtype="float32")
    return np.asarray([embedder.embed_one(text) for text in texts], dtype="float32")


def build_labeled_index(language: str, num_queries: int, use_demo: bool, embedder):
    """Build a FAISS index from a labeled slice and collect (query, gold record_id)."""
    chunker = MultiStrategyChunker()
    parents: list = []
    chunks: list = []
    queries: list[tuple[str, str]] = []

    source = demo_records() if use_demo else iter_msmarco_records(
        language, split="validation", dedup_passages=False
    )
    for record in source:
        if not any(record.selected):
            continue
        if not record.query.strip():
            continue
        record_parents, record_chunks = chunker.chunk_record(record)
        if not record_parents:
            continue
        parents.extend(record_parents)
        chunks.extend(record_chunks)
        queries.append((record.query, record.record_id))
        if len(queries) >= num_queries:
            break

    vectors = embed_passages(embedder, [chunk.embedding_text for chunk in chunks])
    store = FaissHnswVectorStore()
    store.add_embedded(tuple(parents), tuple(chunks), vectors)
    return store, queries


def dcg(relevances: list[int]) -> float:
    return sum(rel / math.log2(rank + 2) for rank, rel in enumerate(relevances))


def evaluate_language(store, queries, embedder, k: int) -> dict[str, float]:
    recall_sum = mrr_sum = ndcg_sum = 0.0
    for query, gold_record_id in queries:
        query_vector = embedder.embed_one(query)
        hits = store.query(query_vector, top_k=k)
        rels = [
            1 if (hit.parent and hit.parent.record_id == gold_record_id and hit.parent.selected) else 0
            for hit in hits
        ]
        recall_sum += 1.0 if any(rels) else 0.0
        first = next((rank for rank, rel in enumerate(rels) if rel), None)
        mrr_sum += 1.0 / (first + 1) if first is not None else 0.0
        ideal = dcg(sorted(rels, reverse=True))
        ndcg_sum += (dcg(rels) / ideal) if ideal else 0.0

    n = max(1, len(queries))
    return {
        f"recall@{k}": recall_sum / n,
        "mrr": mrr_sum / n,
        f"ndcg@{k}": ndcg_sum / n,
        "queries": float(len(queries)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval accuracy on MSMARCO-XI.")
    parser.add_argument("--langs", default="en,hi,mr")
    parser.add_argument("--num-queries", type=int, default=500)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--embedder", choices=("onnx", "hashing"), default="onnx")
    parser.add_argument("--onnx-dir", default="models/e5-small-onnx")
    parser.add_argument("--demo", action="store_true", help="Use demo records (offline smoke test)")
    parser.add_argument("--json", type=Path, help="Optional path to write the full report")
    args = parser.parse_args()

    embedder = build_embedder(args.embedder, args.onnx_dir)
    report: dict[str, object] = {"k": args.k, "embedder": args.embedder, "languages": {}}
    for language in [lang.strip() for lang in args.langs.split(",") if lang.strip()]:
        store, queries = build_labeled_index(language, args.num_queries, args.demo, embedder)
        metrics = evaluate_language(store, queries, embedder, args.k)
        report["languages"][language] = metrics
        print(f"[{language}] " + "  ".join(f"{key}={value:.4f}" for key, value in metrics.items()))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
