# Testing Strategy

## Local Tests

Run:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

Covers:

- Chunking behavior and parent-child metadata.
- Guardrail refusal and grounding checks.
- Percentile latency calculations.
- FAISS vector store add/query/save/load.
- Offline end-to-end pipeline behavior.

## Integration Tests

Add these once artifacts (ONNX models + FAISS indexes) and credentials are available:

- Sarvam `saaras:v3` fixture audio → transcript + detected language.
- Dataset slice ingestion from `ai4bharat/MSMARCO-XI` (`scripts/build_index.py`, streamed + capped).
- `E5OnnxEmbedder` embedding generation for 100 queries (`query: ` prefix, L2-normalized).
- `FaissHnswVectorStore` top-k retrieval for indexed child chunks, incl. save/load round-trip.
- Cross-lingual check: English query retrieves native-script hi/mr passages.
- `OnnxSeq2SeqGenerator` decode time and `max_new_tokens ≤ 32`, with extractive fallback under a tight budget.

`scripts/verify_ingest.py` and `scripts/verify_apis.py` exercise the FAISS round-trip and provider
wiring locally without GPU, downloads, or live credentials.

## Latency Benchmarks

Run:

```bash
PYTHONPATH=src python scripts/benchmark_latency.py --runs 100 --json .data/latency_report.json
```

Reports both a **cold** pass (semantic cache disabled and cleared) and a **warm** pass
(cache enabled) so the required percentiles are not cache-skewed.

Required submission metrics (report the **cold** figures as the headline):

- P50 end-to-end latency.
- P70 end-to-end latency.
- P100 end-to-end latency.

Also track per-stage marks:

- Sarvam STT finalization.
- Query embedding (e5 ONNX).
- Language route + cache lookup.
- Off-topic + confidence gates.
- FAISS retrieval + parent merge.
- SLM decode (or extractive fallback) and grounding check.

## Guardrail Tests

Required cases:

- Unsafe query returns refusal.
- Off-topic query fails the centroid gate (distance > 0.55) and returns refusal.
- Retrieval miss / low confidence (top score < 0.35) returns safe fallback.
- Generated answer with facts outside the retrieved context fails grounding (overlap < 0.30) and is blocked.
- Grounded answer passes.

## Live Demo QA

Before submission:

- Browser microphone permission works.
- Live app link loads on a fresh browser profile.
- Voice query produces transcript.
- Answer shows retrieved context source metadata.
- P50/P70/P100 report exists.
- GitHub README explains setup and architecture.
- Demo video shows the end-to-end flow.
