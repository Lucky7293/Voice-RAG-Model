# Multi-Stage Coding Implementation Plan

Current date in this workspace is August 17, 2026. The task deadline in the PDF is August 22, 2026 at 11:59 PM, so the plan is compressed for hackathon execution.

## Stage 0 - Scope Lock And Repo Setup

Goal: make the task measurable and avoid building random features.

Deliverables:

- `README.md` with task scope and run commands.
- `.env.example` with provider keys and latency settings.
- `configs/pipeline.example.toml` with all major architecture choices.
- `docs/instruction_boundary.md` separating PDF instructions from user instructions.

Exit tests:

- Teammates can explain the required pipeline in one minute.
- The repo has a single known latency target: under 200 ms.
- The chosen STT provider is written down before implementation starts.

## Stage 1 - Dataset Intake

Goal: understand and normalize `ai4bharat/MSMARCO-XI`.

Implementation:

- Load a small development slice first.
- Extract query, answer, translated passages, English passages, selected flags, language, and metadata.
- Store parent documents separately from child chunks.
- Preserve `is_selected` as retrieval metadata.

Files:

- `src/hhgoa_voice_rag/ingest.py`
- `src/hhgoa_voice_rag/models.py`
- `docs/source_extracts/`

Testing:

- Unit test schema normalization on synthetic records.
- Smoke test loading 100 records before attempting the full dataset.
- Verify every child chunk has a valid `parent_id`.

## Stage 2 - Multi-Strategy Chunking

Goal: satisfy the "vast chunking" requirement with a real strategy.

Implementation:

- Semantic sentence splitting with Indic punctuation support.
- Sliding overlap of about 15% to 20%.
- Metadata-aware chunk text: language, query, selected flag, and content.
- Recursive/fixed-window fallback for long text.
- Parent-child retrieval: embed child chunks, return parent context.

Files:

- `src/hhgoa_voice_rag/chunking.py`
- `tests/test_chunking.py`

Testing:

- Chunks stay below target token count.
- Long passages fall back safely.
- Overlap is present between adjacent chunks.
- Parent-child links survive chunking.

## Stage 3 - Embeddings And Vector Retrieval

Goal: make retrieval fast and replaceable.

Implementation:

- Offline hashing embedder for tests.
- Production adapter: `multilingual-e5-small` exported to INT8 ONNX (`query: `/`passage: ` prefixes, L2-normalized).
- In-memory vector store for tests.
- Production adapter: FAISS `IndexHNSWFlat` (M=32, inner product), one index per language.
- Top-k retrieval with cosine scoring and parent merge.

Files:

- `src/hhgoa_voice_rag/embeddings.py`
- `src/hhgoa_voice_rag/vector_store.py`

Testing:

- Retrieval returns the most relevant parent for obvious queries.
- Vector scoring is deterministic.
- Empty index returns no results safely.

## Stage 4 - Speech-To-Text

Goal: support voice input while keeping local development easy.

Implementation:

- Offline text STT adapter for tests and demos.
- Production adapter: Sarvam `saaras:v3` (transcribe + translate-to-English + language detect), ElevenLabs as optional fallback.
- Interface returns final transcript, detected language, and provider metadata.
- Per-language routing selects the matching FAISS index downstream.

Files:

- `src/hhgoa_voice_rag/stt.py`
- `.env.example`

Testing:

- Offline adapter decodes test bytes.
- Invalid audio/text input gives structured errors.
- Production adapter is tested with a short fixture audio clip once API keys are available.

## Stage 5 - Harness And Answer Generation

Goal: avoid raw prompt-in/text-out logic.

Implementation:

- Typed pipeline result object.
- Async orchestration for input checks, embedding, retrieval, generation, and output checks.
- Budget-aware retry boundary around generation.
- Offline extractive answerer for local tests.
- Production adapter: fine-tuned `google/mt5-small` seq2seq SLM served as INT8 ONNX on CPU, with the extractive answerer as a guaranteed-fast fallback when the budget is tight.

Files:

- `src/hhgoa_voice_rag/pipeline.py`
- `src/hhgoa_voice_rag/llm.py`
- `src/hhgoa_voice_rag/api.py`
- `src/hhgoa_voice_rag/cli.py`

Testing:

- End-to-end text query returns grounded answer.
- Off-topic query refuses before generation.
- Empty retrieval returns a safe "not enough context" answer.
- Retry path is covered with a fake failing generator.

## Stage 6 - Guardrails

Goal: show the system knows when not to answer.

Implementation:

- Fast local input policy for unsafe and off-topic prompts.
- Output policy that checks the generated answer against retrieved context (lexical overlap).
- Off-topic centroid gate (query distance from the corpus centroid) and confidence gate (top retrieval score).
- Refusal messages are deterministic and fast.
- Stretch upgrade: local ONNX injection classifier (e.g. Prompt-Guard-86M), off by default.

Files:

- `src/hhgoa_voice_rag/guardrails.py`
- `configs/guardrails.toml`
- `tests/test_guardrails.py`

Testing:

- Unsafe prompt is refused.
- Off-topic prompt is refused.
- Ungrounded answer is blocked.
- Grounded extractive answer passes.

## Stage 7 - Latency Analytics

Goal: produce P50, P70, and P100 metrics across many queries.

Implementation:

- High-resolution stage timing with `time.perf_counter_ns()`.
- Stage marks for STT, embedding, retrieval, guardrails, first token, and final answer.
- Benchmark script with repeated runs.
- Optional SQLite telemetry store for submission evidence.

Files:

- `src/hhgoa_voice_rag/telemetry.py`
- `scripts/benchmark_latency.py`
- `tests/test_telemetry.py`

Testing:

- Percentile calculations are deterministic.
- Benchmark script emits P50/P70/P100.
- Stage timings are non-negative.

## Stage 8 - Live App, Deployment, And Submission

Goal: ship a live, demonstrable system.

Implementation:

- Add a small web UI with microphone capture and streaming text response.
- Add FastAPI endpoint for `/ask_text` and `/ask_voice`.
- Deploy backend and UI.
- Record demo video and process video.
- Publish required social posts by every team member with `#RAGInGoa`.

Files:

- `src/hhgoa_voice_rag/api.py`
- `.github/workflows/ci.yml`
- `docs/testing_strategy.md`

Testing:

- CI runs unit tests.
- Live endpoint health check passes.
- Demo uses real voice input.
- P50/P70/P100 report is generated from a reasonable test query set.

## Recommended Daily Execution

- August 17: finish repo scaffold, chunking, offline pipeline, unit tests.
- August 18: dataset slice ingestion, e5-small ONNX embedder, FAISS index build (GPU notebook).
- August 19: Sarvam STT integration and text API.
- August 20: SLM fine-tune + INT8 ONNX export, guardrails, latency instrumentation.
- August 21: web UI, deployment, benchmark report, demo script.
- August 22: final QA, record videos, social posts, submit once.

