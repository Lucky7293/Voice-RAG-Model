from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .embeddings import E5_DIM, Embedder
from .models import Chunk, ParentDocument, RetrievalHit


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


@dataclass
class InMemoryVectorStore:
    embedder: Embedder
    parent_merge: bool = True
    _chunks: list[Chunk] = field(default_factory=list)
    _vectors: list[list[float]] = field(default_factory=list)
    _parents: dict[str, ParentDocument] = field(default_factory=dict)

    def add(self, parents: tuple[ParentDocument, ...], chunks: tuple[Chunk, ...]) -> None:
        for parent in parents:
            self._parents[parent.parent_id] = parent
        for chunk in chunks:
            self._chunks.append(chunk)
            self._vectors.append(self.embedder.embed_one(chunk.embedding_text))

    def query(self, query_vector: list[float], top_k: int = 3) -> tuple[RetrievalHit, ...]:
        scored = [
            RetrievalHit(
                chunk=chunk,
                score=dot(query_vector, vector),
                parent=self._parents.get(chunk.parent_id),
            )
            for chunk, vector in zip(self._chunks, self._vectors)
        ]
        scored.sort(key=lambda hit: (hit.score, hit.chunk.selected), reverse=True)
        top_hits = scored[: max(0, top_k * 3 if self.parent_merge else top_k)]
        if not self.parent_merge:
            return tuple(top_hits[:top_k])
        return self._merge_by_parent(top_hits, top_k)

    def _merge_by_parent(self, hits: list[RetrievalHit], top_k: int) -> tuple[RetrievalHit, ...]:
        merged: dict[str, RetrievalHit] = {}
        for hit in hits:
            parent_id = hit.chunk.parent_id
            existing = merged.get(parent_id)
            if existing is None or hit.score > existing.score:
                merged[parent_id] = hit
        ordered = sorted(merged.values(), key=lambda hit: hit.score, reverse=True)
        return tuple(ordered[:top_k])

    def __len__(self) -> int:
        return len(self._chunks)


class FaissHnswVectorStore:
    """FAISS ``IndexHNSWFlat`` store (inner-product on L2-normalized vectors).

    Two lifecycles share one class:
      * **Build** (GPU notebook): ``add_embedded(parents, chunks, vectors)`` then
        ``save(dir)``. Vectors are produced by :class:`E5TorchEmbedder`.
      * **Serve** (CPU): ``FaissHnswVectorStore.load(dir)`` then
        ``query(query_vector, top_k)``.

    Parent-merge behavior matches :class:`InMemoryVectorStore` so the two are
    interchangeable behind the pipeline.
    """

    META_FILENAME = "meta.json"
    INDEX_FILENAME = "index.faiss"

    def __init__(
        self,
        *,
        dim: int = E5_DIM,
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
        parent_merge: bool = True,
    ) -> None:
        self.dim = dim
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.parent_merge = parent_merge
        self._chunks: list[Chunk] = []
        self._parents: dict[str, ParentDocument] = {}
        self._index = None

    @staticmethod
    def _import_faiss():
        try:
            import faiss
        except ImportError as exc:  # pragma: no cover - serve/build-only dependency
            raise RuntimeError("Install faiss-cpu to use FaissHnswVectorStore") from exc
        return faiss

    def _ensure_index(self):
        if self._index is None:
            faiss = self._import_faiss()
            index = faiss.IndexHNSWFlat(self.dim, self.m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = self.ef_construction
            index.hnsw.efSearch = self.ef_search
            self._index = index
        return self._index

    def add_embedded(
        self,
        parents: tuple[ParentDocument, ...],
        chunks: tuple[Chunk, ...],
        vectors,
    ) -> None:
        """Add pre-computed, already-normalized embeddings (build time)."""
        import numpy as np

        array = np.asarray(vectors, dtype="float32")
        if array.ndim != 2 or array.shape[1] != self.dim:
            raise ValueError(f"Expected (N, {self.dim}) vectors, got {array.shape}")
        if len(chunks) != array.shape[0]:
            raise ValueError("chunks and vectors length mismatch")
        index = self._ensure_index()
        for parent in parents:
            self._parents[parent.parent_id] = parent
        self._chunks.extend(chunks)
        index.add(array)

    def query(self, query_vector: list[float], top_k: int = 3) -> tuple[RetrievalHit, ...]:
        if self._index is None or not self._chunks:
            return ()
        import numpy as np

        query = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        limit = max(1, top_k * 3 if self.parent_merge else top_k)
        limit = min(limit, len(self._chunks))
        scores, indices = self._index.search(query, limit)

        hits: list[RetrievalHit] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self._chunks[int(idx)]
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    score=float(score),
                    parent=self._parents.get(chunk.parent_id),
                )
            )
        hits.sort(key=lambda hit: (hit.score, hit.chunk.selected), reverse=True)
        if not self.parent_merge:
            return tuple(hits[:top_k])
        return self._merge_by_parent(hits, top_k)

    def _merge_by_parent(self, hits: list[RetrievalHit], top_k: int) -> tuple[RetrievalHit, ...]:
        merged: dict[str, RetrievalHit] = {}
        for hit in hits:
            parent_id = hit.chunk.parent_id
            existing = merged.get(parent_id)
            if existing is None or hit.score > existing.score:
                merged[parent_id] = hit
        ordered = sorted(merged.values(), key=lambda hit: hit.score, reverse=True)
        return tuple(ordered[:top_k])

    def __len__(self) -> int:
        return len(self._chunks)

    def save(self, directory: str | Path) -> None:
        faiss = self._import_faiss()
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._ensure_index(), str(path / self.INDEX_FILENAME))
        meta = {
            "config": {
                "dim": self.dim,
                "m": self.m,
                "ef_construction": self.ef_construction,
                "ef_search": self.ef_search,
                "parent_merge": self.parent_merge,
            },
            "parents": [asdict(parent) for parent in self._parents.values()],
            "chunks": [asdict(chunk) for chunk in self._chunks],
        }
        (path / self.META_FILENAME).write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        ef_search: int | None = None,
        parent_merge: bool | None = None,
    ) -> "FaissHnswVectorStore":
        faiss = cls._import_faiss()
        path = Path(directory)
        with open(path / cls.META_FILENAME, "r", encoding="utf-8") as f:
            meta = json.load(f)
        config = meta.get("config", {})
        store = cls(
            dim=config.get("dim", E5_DIM),
            m=config.get("m", 32),
            ef_construction=config.get("ef_construction", 200),
            ef_search=ef_search if ef_search is not None else config.get("ef_search", 64),
            parent_merge=parent_merge if parent_merge is not None else config.get("parent_merge", True),
        )
        index = faiss.read_index(str(path / cls.INDEX_FILENAME))
        index.hnsw.efSearch = store.ef_search
        store._index = index
        store._parents = {row["parent_id"]: ParentDocument(**row) for row in meta["parents"]}
        store._chunks = [Chunk(**row) for row in meta["chunks"]]
        del meta
        return store
