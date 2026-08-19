"""Build per-language FAISS HNSW indexes from ai4bharat/MSMARCO-XI.

Designed for the Colab/Kaggle GPU notebook (``notebooks/build_index_gpu.ipynb``)
because the desktop has no GPU: it streams the dataset, dedups + caps passages,
chunks with the two-strategy chunker, embeds with multilingual-e5-small, builds
one ``IndexHNSWFlat`` per language, computes off-topic centroids, and writes the
artifacts the serve pipeline loads.

Layout written under ``--out``:
    <out>/<lang>/index.faiss + meta.json     (one FaissHnswVectorStore each)
    <out>/centroids.json                     ({lang: vec, ..., "global": vec})
    <out>/index_manifest.json                (per-language build stats)

Local smoke test without a GPU or downloads is possible with
``--embedder hashing --max-passages 50`` (uses the deterministic HashingEmbedder).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hhgoa_voice_rag.chunking import MultiStrategyChunker
from hhgoa_voice_rag.ingest import demo_records, iter_msmarco_records
from hhgoa_voice_rag.vector_store import FaissHnswVectorStore


def build_embedder(kind: str, model: str, onnx_dir: str, batch_size: int):
    if kind == "torch":
        from hhgoa_voice_rag.embeddings import E5TorchEmbedder

        return E5TorchEmbedder(model, batch_size=batch_size)
    if kind == "onnx":
        from hhgoa_voice_rag.embeddings import E5OnnxEmbedder

        return E5OnnxEmbedder(onnx_dir)
    if kind == "hashing":
        from hhgoa_voice_rag.embeddings import HashingEmbedder

        return HashingEmbedder()
    raise ValueError(f"Unknown embedder kind: {kind}")


def embed_passages(embedder, texts: list[str], batch_size: int):
    import numpy as np

    if not texts:
        return np.zeros((0, embedder.dimensions), dtype="float32")
    if hasattr(embedder, "embed_passages"):
        blocks = []
        for start in range(0, len(texts), batch_size):
            block = embedder.embed_passages(texts[start : start + batch_size])
            blocks.append(np.asarray(block, dtype="float32"))
            print(f"    embedded {min(start + batch_size, len(texts))}/{len(texts)}")
        return np.vstack(blocks)
    # Fallback for the hashing embedder (query == passage space).
    return np.asarray([embedder.embed_one(text) for text in texts], dtype="float32")


def collect_records(language: str, split: str, max_passages: int, use_demo: bool):
    """Chunk records until the per-language passage (parent) cap is reached."""
    chunker = MultiStrategyChunker()
    all_parents: list = []
    all_chunks: list = []
    parent_count = 0

    source = demo_records() if use_demo else iter_msmarco_records(language, split=split)
    for record in source:
        parents, chunks = chunker.chunk_record(record)
        if not parents:
            continue
        all_parents.extend(parents)
        all_chunks.extend(chunks)
        parent_count += len(parents)
        if parent_count >= max_passages:
            break
    return all_parents, all_chunks


def build_language_index(
    language: str,
    *,
    split: str,
    max_passages: int,
    embedder,
    batch_size: int,
    out_dir: Path,
    use_demo: bool,
):
    print(f"[{language}] collecting + chunking (cap {max_passages} passages)...")
    parents, chunks = collect_records(language, split, max_passages, use_demo)
    print(f"[{language}] {len(parents)} parents, {len(chunks)} chunks; embedding...")

    vectors = embed_passages(embedder, [chunk.embedding_text for chunk in chunks], batch_size)

    store = FaissHnswVectorStore()
    store.add_embedded(tuple(parents), tuple(chunks), vectors)
    lang_dir = out_dir / language
    store.save(lang_dir)
    print(f"[{language}] saved index -> {lang_dir}")

    # Off-topic centroid: L2-normalized mean of this language's chunk vectors.
    import numpy as np

    centroid = None
    if len(vectors):
        mean = vectors.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        centroid = (mean / norm).astype("float32") if norm else mean.astype("float32")

    strategies: dict[str, int] = {}
    for chunk in chunks:
        strategies[chunk.strategy] = strategies.get(chunk.strategy, 0) + 1

    stats = {
        "language": language,
        "parents": len(parents),
        "chunks": len(chunks),
        "strategies": strategies,
    }
    return centroid, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build per-language FAISS indexes from MSMARCO-XI.")
    parser.add_argument("--langs", default="en,hi,mr", help="Comma-separated language codes")
    parser.add_argument("--split", default="train", help="Dataset split (train/validation)")
    parser.add_argument("--max-passages", type=int, default=100_000, help="Passage cap per language")
    parser.add_argument("--out", type=Path, default=Path(".data/index"), help="Output directory")
    parser.add_argument(
        "--embedder",
        choices=("torch", "onnx", "hashing"),
        default="torch",
        help="torch=GPU build (default), onnx=CPU, hashing=offline smoke test",
    )
    parser.add_argument("--model", default="intfloat/multilingual-e5-small")
    parser.add_argument("--onnx-dir", default="models/e5-small-onnx")
    parser.add_argument("--batch", type=int, default=512, help="Embedding batch size")
    parser.add_argument("--demo", action="store_true", help="Use built-in demo records (no download)")
    args = parser.parse_args()

    languages = [lang.strip() for lang in args.langs.split(",") if lang.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    embedder = build_embedder(args.embedder, args.model, args.onnx_dir, args.batch)

    centroids: dict[str, list[float]] = {}
    manifest: dict[str, object] = {
        "dataset": "ai4bharat/MSMARCO-XI",
        "embedder": args.embedder,
        "model": args.model,
        "split": args.split,
        "max_passages": args.max_passages,
        "languages": {},
    }

    import numpy as np

    global_sum = None
    global_count = 0
    for language in languages:
        centroid, stats = build_language_index(
            language,
            split=args.split,
            max_passages=args.max_passages,
            embedder=embedder,
            batch_size=args.batch,
            out_dir=args.out,
            use_demo=args.demo,
        )
        manifest["languages"][language] = stats
        if centroid is not None:
            centroids[language] = centroid.tolist()
            weighted = centroid * stats["chunks"]
            global_sum = weighted if global_sum is None else global_sum + weighted
            global_count += stats["chunks"]

    if global_sum is not None and global_count:
        norm = float(np.linalg.norm(global_sum))
        global_centroid = global_sum / norm if norm else global_sum
        centroids["global"] = global_centroid.astype("float32").tolist()

    (args.out / "centroids.json").write_text(json.dumps(centroids), encoding="utf-8")
    (args.out / "index_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote centroids.json ({len(centroids)} centroids) + index_manifest.json")
    print(f"Done. Set INDEX_DIR={args.out} for the serve pipeline.")


if __name__ == "__main__":
    main()
