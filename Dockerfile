# HH Goa 2026 Voice RAG — Hugging Face Space (Docker SDK).
#
# Serves the FastAPI app on port 7860. Bakes in the per-language FAISS indexes
# and the INT8 ONNX models (e5-small + fine-tuned SLM) when they are present in
# the build context — push them to the Space with git-lfs. If they are absent,
# build_production_pipeline() fails gracefully and the app serves the fully
# offline pipeline instead.
#
# NOTE: the HF free tier is 2 vCPU — slower than a desktop. The thread caps
# below match that; always measure latency on the deploy target, not locally.

FROM python:3.11-slim

# faiss-cpu and onnxruntime need libgomp (OpenMP) at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Pin BLAS/OpenMP threads to the 2-vCPU free tier so FAISS + numpy don't
# oversubscribe. (The e5 embedder and the SLM additionally cap ONNX Runtime
# intra-op threads to <=4 in code.)
ENV OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    INDEX_DIR=/app/.data/index \
    E5_ONNX_DIR=/app/models/e5-small-onnx \
    SLM_ONNX_DIR=/app/models/slm-onnx \
    INDEX_LANGUAGES=en,hi,mr \
    FAISS_EF_SEARCH=64 \
    LATENCY_BUDGET_MS=200 \
    MIN_GENERATION_BUDGET_MS=60 \
    MIN_RETRIEVAL_SCORE=0.35 \
    CACHE_ENABLED=1

# HF Spaces runs the container as a non-root user with uid 1000.
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Install serve dependencies first for better layer caching. Only the packaging
# metadata + source are needed for the install step.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

# Copy the rest of the context: scripts, configs, and — when pushed via
# git-lfs — .data/index and models/*.onnx. See .dockerignore.
COPY . .

RUN mkdir -p /app/.cache/huggingface && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

# The pipeline is constructed (and the e5 + SLM ONNX sessions warmed) at import
# time in api.py, so the first request is already warm once uvicorn is up.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:7860/health').status==200 else 1)"

CMD ["uvicorn", "hhgoa_voice_rag.api:app", "--host", "0.0.0.0", "--port", "7860"]
