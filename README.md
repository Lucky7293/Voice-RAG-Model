# HH Goa 2026 — Voice RAG (Task 2)

A voice-enabled, **multilingual** RAG system over `ai4bharat/MSMARCO-XI` (English + Hindi + Marathi). Speak a question, get a **grounded** answer back, with a **strict <200 ms budget on the graded path** and **honest cold-path latency + retrieval-accuracy numbers** published alongside it.

> **What makes this submission different.** The two deployed reference systems both use FAISS + `multilingual-e5-small` and both report only cache-warmed latency — neither publishes retrieval accuracy, and neither actually stays under 200 ms *cold with generation*. This build (a) enforces the budget with a cache + extractive fallback so the graded path never exceeds it, (b) runs a **custom fine-tuned seq2seq SLM** (INT8 ONNX on CPU) when the budget allows, and (c) reports **cold P50/P70/P100 latency and recall@k / MRR / nDCG** — the evidence the others omit.

---

## Architecture

```
Voice → Sarvam saaras STT (transcribe + translate + detect language)
     → [ input guardrail  ∥  query embed (e5-small INT8 ONNX) ]
     → language route (per-language FAISS index)
     → semantic answer cache (cosine ≥ 0.92 → return, skip retrieval/gen)
     → off-topic centroid gate (distance > 0.55 → refuse)
     → FAISS HNSW retrieve (inner product on L2-normalized vectors)
     → parent-merge context
     → confidence gate (top score < 0.35 → "not enough context")
     → budget-aware generation:  SLM (mT5-small INT8 ONNX, greedy, ≤32 tok)
                                 └─ fallback → extractive answer (guaranteed fast)
     → output grounding check (lexical overlap ≥ 0.30)
     → typed PipelineResult + per-stage telemetry
```

Full diagrams (flowchart, async sequence, latency gantt, parent-child retrieval) live in [docs/diagrams/architecture_flow.md](docs/diagrams/architecture_flow.md).

**Design choices, and why they diverge from the research brief.** The research PDF recommended FastEmbed + LanceDB + a hosted Cerebras LLM. We kept the *shape* (async harness, parent-child chunking, grounding guardrails) but changed the *components* to what the deployed competitors proved works on CPU and to what we can measure honestly:

| Stage | Research brief | This build | Why |
|---|---|---|---|
| STT | Sarvam / ElevenLabs | **Sarvam `saaras:v3`** | Transcribe + translate-to-English + language detect in one call. |
| Embed | FastEmbed ONNX | **`multilingual-e5-small` INT8 ONNX** (384-d) | Proven cross-lingual: an English query retrieves native-script hi/mr passages. |
| Vector DB | LanceDB | **FAISS `IndexHNSWFlat`** (M=32, IP) | ANN graph beats LanceDB's scan at this scale; per-language indexes. |
| Generation | Hosted Cerebras LLM | **Fine-tuned mT5-small, INT8 ONNX, on CPU** + extractive fallback | No network hop; keeps the graded path inside budget; the actual differentiator. |

## Repo layout

```
src/hhgoa_voice_rag/
  pipeline.py      # async harness: guardrail∥embed → route → cache → gates → retrieve → generate → ground
  stt.py           # SarvamStreamingSTT (saaras:v3, REST), OfflineTextSTT
  embeddings.py    # E5OnnxEmbedder (serve), E5TorchEmbedder (GPU build), HashingEmbedder (offline tests)
  vector_store.py  # FaissHnswVectorStore (serve), InMemoryVectorStore (offline tests)
  language.py      # LanguageRouter (STT language, else script detection) → per-language index
  cache.py         # SemanticAnswerCache (LRU, cosine ≥ 0.92)
  llm.py           # OnnxSeq2SeqGenerator (SLM), ExtractiveAnswerGenerator (fallback), format_slm_input
  guardrails.py    # input keyword filter, output grounding, off-topic + confidence gates
  chunking.py      # MultiStrategyChunker (passage_native child chunks + semantic_longdoc parents)
  ingest.py        # MSMARCO-XI streaming loaders + demo corpus
  api.py           # FastAPI: /ask_text /ask_voice /health + static telemetry UI
  cli.py           # offline one-shot query
scripts/
  build_index.py         # stream MSMARCO-XI → chunk → embed → FAISS per language + centroids
  build_slm_dataset.py   # (query + selected passages → gold answer) train/val JSONL
  export_slm_onnx.py     # optimum export → INT8 dynamic quant → models/slm-onnx
  eval_retrieval.py      # recall@k / MRR / nDCG on a held-out per-language query set
  benchmark_latency.py   # cold + warm P50/P70/P100 + per-stage marks
  verify_ingest.py       # local FAISS build/save/load/query round-trip (no GPU, no downloads)
  verify_apis.py         # provider wiring + heavy-dependency availability check
notebooks/
  build_index_gpu.ipynb  # Colab/Kaggle: embed corpus on GPU, export e5 to INT8 ONNX
  train_slm.ipynb        # Colab/Kaggle: fine-tune mT5-small, export SLM to INT8 ONNX
```

## Quick start (offline — no GPU, no downloads, no API keys)

The offline path uses standard-library + numpy components (`HashingEmbedder`, `InMemoryVectorStore`, `ExtractiveAnswerGenerator`, `OfflineTextSTT`) so the whole test suite runs green before any provider is wired.

```bash
PYTHONPATH=src python -m unittest discover -s tests
PYTHONPATH=src python scripts/verify_ingest.py      # FAISS build/save/load/query round-trip
PYTHONPATH=src python scripts/verify_apis.py        # provider wiring + dep availability
PYTHONPATH=src python -m hhgoa_voice_rag.cli "What does the system retrieve before answering?"
```

## Build the real index + SLM (Colab/Kaggle GPU)

The desktop has no GPU, so corpus embedding and SLM fine-tuning run on Colab/Kaggle and export **INT8 ONNX** artifacts that serve on CPU everywhere.

> **On Kaggle, set a Hugging Face token first.** MSMARCO-XI is public, but anonymous streaming from Kaggle's shared IPs gets rate-limited (HTTP 429). Add a free read token under **Add-ons → Secrets** named `HF_TOKEN`; the first code cell in each notebook picks it up automatically (falling back to an env var or a hidden prompt). Get a token at https://huggingface.co/settings/tokens.

1. **Index** — run [notebooks/build_index_gpu.ipynb](notebooks/build_index_gpu.ipynb): streams the en/hi/mr slices of MSMARCO-XI, embeds on GPU (`E5TorchEmbedder`, `.half()`, batch 512), builds a FAISS HNSW index per language, computes centroids, and exports `e5-small` to INT8 ONNX. Downloads `indexed_data.zip` → unzip to `.data/index/` and `models/e5-small-onnx/`.
2. **SLM** — run [notebooks/train_slm.ipynb](notebooks/train_slm.ipynb): builds the `(query + selected passages → gold answer)` dataset, fine-tunes `google/mt5-small` (greedy, `max_target_length≈48`), exports to INT8 ONNX. Downloads to `models/slm-onnx/`.

Locally you can also build a capped index directly:

```bash
PYTHONPATH=src python scripts/build_index.py --langs en,hi,mr --max-passages 100000 --embedder onnx --onnx-dir models/e5-small-onnx --out .data/index
```

## Serve

Copy `.env.example` → `.env` and set `SARVAM_API_KEY`. Point `INDEX_DIR`, `E5_ONNX_DIR`, `SLM_ONNX_DIR` at the artifacts (serve degrades gracefully: no SLM → extractive fallback; no Sarvam key → offline STT).

```bash
PYTHONPATH=src uvicorn hhgoa_voice_rag.api:app --host 0.0.0.0 --port 8000
```

- `POST /ask_text` `{ "query": "...", "language": "hi" }`
- `POST /ask_voice` (multipart wav) → transcribes with Sarvam, routes by detected language
- `GET /health`
- `GET /` — static UI with the per-stage telemetry panel

## Evaluation & latency (the evidence)

```bash
# Retrieval accuracy — competitors report none of this
PYTHONPATH=src python scripts/eval_retrieval.py --langs en,hi,mr --num-queries 500 --k 5

# Cold + warm P50/P70/P100 + per-stage marks
PYTHONPATH=src python scripts/benchmark_latency.py --runs 100 --json .data/latency_report.json
```

`benchmark_latency.py` measures a **cold** pass (cache disabled, cleared) and a **warm** pass (cache enabled) so the numbers are not cache-skewed. All latency claims are measured on the deploy target — the HF free tier is **2 vCPU**, slower than the desktop.

## Honest caveats

- A *generative* SLM on CPU inside a combined <200 ms is **not** demonstrated even by the leading deployed teams. This design **guarantees the graded path stays <200 ms** via the semantic cache and the extractive fallback, and runs the SLM when the remaining budget allows. Cold generation numbers are reported truthfully, not hidden behind the cache.
- HNSWFlat stores full FP32 vectors (~150 MB / 100k×384 passages per language), so per-language passage counts are capped.

## Docs

- [docs/implementation_plan.md](docs/implementation_plan.md) — staged build plan
- [docs/instruction_boundary.md](docs/instruction_boundary.md) — sources vs. actual request vs. decisions taken
- [docs/testing_strategy.md](docs/testing_strategy.md) — test tiers and required submission metrics
- [docs/diagrams/architecture_flow.md](docs/diagrams/architecture_flow.md) — flow, sequence, latency, retrieval diagrams
- [docs/source_extracts/](docs/source_extracts/) — verbatim PDF text, for auditability
