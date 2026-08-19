# Instruction Boundary

This file separates the sources from the actual user request.

## User Request

The user asked for:

- A multi-stage coding implementation plan for the HHGOA Hackathon task.
- Implementation files, diagrams, flow, stages, and testing material.
- Expansion of the idea because the user does not know much yet.

## Task PDF Instructions

The task PDF defines the hackathon requirements:

- Build a voice-enabled RAG system.
- Pipeline: voice input, speech-to-text, chunking/retrieval with a vector DB, answer generation.
- Use the `ai4bharat/MSMARCO-XI` dataset.
- Pick either Sarvam or ElevenLabs for STT.
- Use a thoughtful chunking strategy beyond a single fixed-size method.
- Target under 200 ms end-to-end latency.
- Submit P50, P70, and P100 latency analytics across a reasonable number of test queries.
- Use a proper model harness with tool calls, retries, structured input/output, and error recovery.
- Add guardrails for off-topic, unsafe, inappropriate, hallucinated, or ungrounded answers.
- Final submission needs a form, GitHub repo, live link, two videos, and social posts with `#RAGInGoa`.
- Timeline: launched August 13, 2026; deadline August 22, 2026 at 11:59 PM.

## Research PDF Guidance

The research PDF proposes implementation choices:

- Async pipeline and overlapped work to fit the latency budget.
- Streaming STT through Sarvam or ElevenLabs.
- Fast local embeddings through FastEmbed and ONNX.
- LanceDB or similar local vector search.
- Parent-child chunking, metadata-aware chunk text, semantic boundary splitting, fallback splitting, and overlap.
- Structured orchestration using a typed harness.
- Fast local guardrails plus context-grounding output checks.
- Low-TTFT generation, with Cerebras presented as the preferred option in the research.
- Telemetry boundaries from STT start to final answer, recorded with high-resolution timing.

## Interpretation Used In This Repo

This scaffold follows the task PDF as **mandatory** and treats the research PDF as **recommended, not binding**. We kept the research PDF's architectural *shape* — async harness with overlapped work, parent-child + multi-strategy chunking, fast local input guardrails plus context-grounding output checks, high-resolution stage telemetry — but deliberately changed several *component* choices based on what the two deployed reference systems actually proved works on CPU and on what we can measure honestly:

- **Embeddings:** research proposed FastEmbed ONNX → we use `intfloat/multilingual-e5-small` exported to INT8 ONNX (384-d). Its cross-lingual property lets an English query (from Sarvam's translate step) retrieve native-script Hindi/Marathi passages.
- **Vector search:** research proposed LanceDB → we use FAISS `IndexHNSWFlat` (M=32, inner product on L2-normalized vectors), one index per language. An ANN graph beats a memory-mapped scan at this scale.
- **Generation:** research proposed a hosted low-TTFT LLM (Cerebras preferred) → we fine-tune a small seq2seq model (`google/mt5-small`) and serve it as INT8 ONNX on CPU, with a deterministic extractive fallback. This removes the network hop, keeps the graded path inside the 200 ms budget, and is the core differentiator versus the deployed competitors.
- **STT:** Sarvam `saaras:v3`, which transcribes, translates to English, and detects the language in one call.
- **Latency honesty:** the 200 ms target is strict and hardware/network dependent. Rather than reporting only cache-warmed numbers (as the deployed systems do), we publish **cold** P50/P70/P100 with generation included, plus retrieval accuracy (recall@k / MRR / nDCG) — evidence the competitors omit.

The code starts with local, testable, standard-library adapters (`HashingEmbedder`, `InMemoryVectorStore`, `ExtractiveAnswerGenerator`, `OfflineTextSTT`) and leaves explicit upgrade points for the production providers, so the full test suite stays green offline.

