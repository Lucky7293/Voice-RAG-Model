from __future__ import annotations

import math
import os
import re
from hashlib import blake2b
from pathlib import Path
from typing import Protocol, Sequence

TOKEN_RE = re.compile(r"[\w\u0900-\u0963\u0966-\u0D7F]+", re.UNICODE)

# intfloat/multilingual-e5-* models require these instruction prefixes.
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "
E5_MODEL_NAME = "intfloat/multilingual-e5-small"
E5_DIM = 384


def _default_threads() -> int:
    return min(4, os.cpu_count() or 4)


class Embedder(Protocol):
    dimensions: int

    def embed_one(self, text: str) -> list[float]:
        ...


class HashingEmbedder:
    """Deterministic local embedder for tests and offline demos."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in TOKEN_RE.findall(text.lower()):
            digest = blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] % 2 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]


class E5OnnxEmbedder:
    """CPU serve embedder for ``intfloat/multilingual-e5-small`` exported to ONNX.

    Torch-free by design: it runs onnxruntime directly with the HF tokenizer and
    does mean-pooling + L2 normalization in numpy, so the serve image only needs
    ``onnxruntime`` + ``transformers`` (tokenizer) + ``numpy``. ``embed_one``
    applies the E5 ``"query: "`` prefix; passages are embedded at index-build time
    (see :class:`E5TorchEmbedder`). Thread count is capped for predictable latency.
    """

    dimensions = E5_DIM

    def __init__(
        self,
        model_dir: str | os.PathLike[str],
        *,
        query_prefix: str = E5_QUERY_PREFIX,
        max_length: int = 192,
        num_threads: int | None = None,
        warmup: bool = True,
    ) -> None:
        try:
            import numpy as np
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - serve-only dependency
            raise RuntimeError(
                "Install onnxruntime + transformers to use E5OnnxEmbedder"
            ) from exc

        self._np = np
        self.query_prefix = query_prefix
        self.max_length = max_length

        onnx_path = self._resolve_onnx(Path(model_dir))
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads or _default_threads()
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_names = {node.name for node in self.session.get_inputs()}
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        if warmup:
            self.embed_one("warmup")

    @staticmethod
    def _resolve_onnx(model_dir: Path) -> Path:
        if model_dir.is_file():
            return model_dir
        for candidate in ("model_quantized.onnx", "model_int8.onnx", "model.onnx"):
            path = model_dir / candidate
            if path.exists():
                return path
        raise FileNotFoundError(f"No ONNX model file found under {model_dir}")

    def _embed_batch(self, texts: Sequence[str], prefix: str):
        np = self._np
        encoded = self.tokenizer(
            [prefix + text for text in texts],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        feed = {
            name: value.astype("int64")
            for name, value in encoded.items()
            if name in self._input_names
        }
        # The ONNX export may require token_type_ids even though the tokenizer
        # doesn't produce it (e.g. multilingual-e5-small via optimum). Generate
        # a zero tensor of the same shape as input_ids when this happens.
        if "token_type_ids" in self._input_names and "token_type_ids" not in feed:
            feed["token_type_ids"] = np.zeros_like(encoded["input_ids"]).astype("int64")
        last_hidden = self.session.run(None, feed)[0]  # (B, T, H)
        mask = encoded["attention_mask"].astype("float32")  # (B, T)
        summed = (last_hidden * mask[..., None]).sum(axis=1)
        counts = np.clip(mask.sum(axis=1, keepdims=True), 1e-9, None)
        pooled = summed / counts
        norm = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
        return (pooled / norm).astype("float32")

    def embed_one(self, text: str) -> list[float]:
        return self._embed_batch([text], self.query_prefix)[0].tolist()

    def embed_queries(self, texts: Sequence[str]):
        return self._embed_batch(texts, self.query_prefix)

    def embed_passages(self, texts: Sequence[str]):
        return self._embed_batch(texts, E5_PASSAGE_PREFIX)


class E5TorchEmbedder:
    """GPU/CPU embedder used only at index-build time (Colab/Kaggle notebook).

    Wraps SentenceTransformer for ``intfloat/multilingual-e5-small`` with FP16 on
    CUDA and large batches. Never imported on the serve path.
    """

    dimensions = E5_DIM

    def __init__(
        self,
        model_name: str = E5_MODEL_NAME,
        *,
        device: str | None = None,
        fp16: bool = True,
        batch_size: int = 512,
    ) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - build-only dependency
            raise RuntimeError(
                "Install sentence-transformers + torch to use E5TorchEmbedder"
            ) from exc

        resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=resolved)
        if fp16 and resolved == "cuda":
            self.model = self.model.half()
        self.device = resolved
        self.batch_size = batch_size

    def _embed(self, texts: Sequence[str], prefix: str):
        vectors = self.model.encode(
            [prefix + text for text in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype("float32")

    def embed_passages(self, texts: Sequence[str]):
        return self._embed(texts, E5_PASSAGE_PREFIX)

    def embed_queries(self, texts: Sequence[str]):
        return self._embed(texts, E5_QUERY_PREFIX)

    def embed_one(self, text: str) -> list[float]:
        return self.embed_queries([text])[0].tolist()

