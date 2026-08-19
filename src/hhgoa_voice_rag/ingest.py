from __future__ import annotations

from hashlib import blake2b
from typing import Any, Iterator

from .chunking import MultiStrategyChunker
from .embeddings import HashingEmbedder
from .models import SourceRecord
from .vector_store import InMemoryVectorStore

# ai4bharat/MSMARCO-XI ships a per-language *loading script* (ms_marco_translations.py)
# defining configs like "hi"/"mr". Modern datasets (>=3.0) no longer executes dataset
# scripts, so those configs are invisible (only a "default" config is exposed) and
# ``load_dataset(..., "hi", ...)`` fails with "BuilderConfig 'hi' not found". We instead
# point the generic parquet builder straight at the per-language files:
# ``train/<prefix>train.parquet`` and ``validation/<prefix>val.parquet``.
MSMARCO_XI_DATASET = "ai4bharat/MSMARCO-XI"

# Our language codes -> the dataset's 3-letter parquet file prefixes.
MSMARCO_XI_LANG_PREFIX = {
    "hi": "hin", "mr": "mar", "as": "asm", "bn": "ben", "gu": "guj",
    "kn": "kan", "ml": "mal", "ne": "nep", "or": "ori", "pa": "pan",
    "sa": "san", "ta": "tam", "te": "tel", "ur": "urd",
}
# English text (``Eng_Query`` / ``Eng_Answer`` / ``English_passages``) is present in
# every language file, so the ``en`` index is built from a base language's parquet.
ENGLISH_SOURCE_CONFIG = "hi"


def _msmarco_parquet_uri(language: str, split: str) -> str:
    """``hf://`` URI of the parquet file for one language + split.

    Files are named ``train/<prefix>train.parquet`` and ``validation/<prefix>val.parquet``.
    Note: Telugu (``te``) exists only in ``validation`` (no ``teltrain.parquet``).
    """
    prefix = MSMARCO_XI_LANG_PREFIX.get(language)
    if prefix is None:
        raise ValueError(
            f"No MSMARCO-XI file for language {language!r}; known: {sorted(MSMARCO_XI_LANG_PREFIX)}"
        )
    if split == "train":
        name = f"train/{prefix}train.parquet"
    elif split == "validation":
        name = f"validation/{prefix}val.parquet"
    else:
        raise ValueError(f"Unknown split {split!r} (expected 'train' or 'validation').")
    return f"hf://datasets/{MSMARCO_XI_DATASET}/{name}"


def _first_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        for item in value:
            text = str(item).strip()
            if text:
                return text
        return ""
    return str(value or "").strip()


def normalize_record(raw: dict[str, Any], record_id: str, default_language: str = "unknown") -> SourceRecord:
    passages = raw.get("passages") or {}
    translated = tuple(passages.get("Translated_passages") or passages.get("translated_passages") or ())
    english = passages.get("English_passages") or passages.get("english_passages") or ()
    selected = passages.get("is_selected") or ()
    
    if not english and "passage_text" in passages:
        english = passages.get("passage_text", [])
        selected = passages.get("is_selected", [])
        
    answers = raw.get("answers") or raw.get("Answer") or raw.get("answer") or []
    if isinstance(answers, list) and len(answers) > 0:
        answer_str = str(answers[0])
    else:
        answer_str = str(answers)

    return SourceRecord(
        record_id=str(raw.get("id") or raw.get("query_id") or record_id),
        query=str(raw.get("query") or ""),
        answer=answer_str,
        language=str(raw.get("language") or raw.get("lang") or default_language),
        translated_passages=tuple(str(value) for value in translated),
        english_passages=tuple(str(value) for value in english),
        selected=tuple(int(value) for value in selected),
        metadata=dict(raw.get("meta") or {}),
    )


def demo_records() -> tuple[SourceRecord, ...]:
    return (
        SourceRecord(
            record_id="demo-1",
            query="What does a RAG system do before answering?",
            answer="It retrieves relevant context before generating an answer.",
            language="en",
            translated_passages=(
                "A retrieval augmented generation system first searches a knowledge base for relevant context. It then uses the retrieved passages to produce a grounded answer.",
            ),
            english_passages=(
                "A retrieval augmented generation system first searches a knowledge base for relevant context. It then uses the retrieved passages to produce a grounded answer.",
            ),
            selected=(1,),
        ),
        SourceRecord(
            record_id="demo-2",
            query="Why are guardrails useful?",
            answer="Guardrails prevent unsafe, off-topic, or ungrounded responses.",
            language="en",
            translated_passages=(
                "Guardrails check user input and model output. They help the assistant refuse unsafe requests and avoid answers that are not supported by retrieved context.",
            ),
            english_passages=(
                "Guardrails check user input and model output. They help the assistant refuse unsafe requests and avoid answers that are not supported by retrieved context.",
            ),
            selected=(1,),
        ),
        SourceRecord(
            record_id="demo-3",
            query="How is latency measured?",
            answer="Latency is measured with percentiles across repeated test queries.",
            language="en",
            translated_passages=(
                "Latency analytics should report P50, P70, and P100 values across many test queries. A single best-case run is not enough for the hackathon submission.",
            ),
            english_passages=(
                "Latency analytics should report P50, P70, and P100 values across many test queries. A single best-case run is not enough for the hackathon submission.",
            ),
            selected=(1,),
        ),
    )


def build_demo_store() -> InMemoryVectorStore:
    embedder = HashingEmbedder()
    chunker = MultiStrategyChunker()
    store = InMemoryVectorStore(embedder=embedder)
    for record in demo_records():
        parents, chunks = chunker.chunk_record(record)
        store.add(parents, chunks)
    return store


def msmarco_row_to_record(
    raw: dict[str, Any],
    language: str,
    record_id: str,
    *,
    english: bool,
) -> SourceRecord:
    """Map one MSMARCO-XI row to a :class:`SourceRecord`.

    ``english=True`` uses the English source fields (``Eng_Query`` / ``Eng_Answer``
    / ``English_passages``) for the ``en`` index. Otherwise the translated fields
    (``query`` / ``Answer`` / ``Translated_passages``) are used for the Indic index,
    with English kept alongside so the chunker/telemetry can show a gloss.
    """
    passages = raw.get("passages") or {}
    english_passages = tuple(str(p) for p in (passages.get("English_passages") or ()))
    translated_passages = tuple(str(p) for p in (passages.get("Translated_passages") or ()))
    selected = tuple(int(v) for v in (passages.get("is_selected") or ()))

    if english:
        query = _first_text(raw.get("Eng_Query"))
        answer = _first_text(raw.get("Eng_Answer") or raw.get("Answer"))
        # For the English index the "primary" passage text must be English, so the
        # chunker (translated_text or english_text) embeds the English passage.
        primary_passages = english_passages
    else:
        query = _first_text(raw.get("query") or raw.get("Eng_Query"))
        answer = _first_text(raw.get("Answer") or raw.get("Eng_Answer"))
        primary_passages = translated_passages or english_passages

    return SourceRecord(
        record_id=str(raw.get("query_id") or record_id),
        query=query,
        answer=answer,
        language=language,
        translated_passages=primary_passages,
        english_passages=english_passages,
        selected=selected,
        metadata={
            "query_type": raw.get("query_type"),
            "source_lang": raw.get("source_lang"),
            "target_lang": raw.get("target_lang"),
        },
    )


def _dedup_record(record: SourceRecord, seen: set[str]) -> SourceRecord | None:
    """Drop passages whose primary text was already emitted (global dedup).

    Keeps the translated/english/selected lists aligned. Returns ``None`` if no
    unseen passage remains so the caller can skip the record entirely.
    """
    keep_translated: list[str] = []
    keep_english: list[str] = []
    keep_selected: list[int] = []
    count = max(len(record.translated_passages), len(record.english_passages))
    for i in range(count):
        translated = record.translated_passages[i] if i < len(record.translated_passages) else ""
        english = record.english_passages[i] if i < len(record.english_passages) else ""
        primary = translated or english
        if not primary.strip():
            continue
        digest = blake2b(primary.encode("utf-8"), digest_size=12).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        keep_translated.append(translated)
        keep_english.append(english)
        keep_selected.append(record.selected[i] if i < len(record.selected) else 0)

    if not keep_translated:
        return None
    return SourceRecord(
        record_id=record.record_id,
        query=record.query,
        answer=record.answer,
        language=record.language,
        translated_passages=tuple(keep_translated),
        english_passages=tuple(keep_english),
        selected=tuple(keep_selected),
        metadata=record.metadata,
    )


def iter_msmarco_records(
    language: str,
    *,
    split: str = "train",
    limit: int | None = None,
    config: str | None = None,
    dedup_passages: bool = True,
    require_answer: bool = False,
) -> Iterator[SourceRecord]:
    """Stream :class:`SourceRecord`s from ai4bharat/MSMARCO-XI.

    Streamed (never full-loaded — the dataset is ~55GB). ``language`` selects the
    output/index language: ``en`` reads English fields from the ``config`` config
    (default ``hi``); an Indic code reads its own config's translated fields.
    ``limit`` caps the number of *records yielded* (post-dedup, post-answer-filter).
    """
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install 'huggingface_hub' and 'pyarrow' to load MSMARCO-XI.") from exc

    english = language == "en"
    base_lang = config or (ENGLISH_SOURCE_CONFIG if english else language)
    data_uri = _msmarco_parquet_uri(base_lang, split)
    filename = data_uri.split(f"hf://datasets/{MSMARCO_XI_DATASET}/")[1]
    
    # We bypass the `datasets` library entirely to avoid PyArrow chunked nested 
    # array crashes (`ArrowNotImplementedError`) which occur in pyarrow.dataset.Scanner.
    # Instead, we download the parquet file directly and read it row-group by row-group.
    local_path = hf_hub_download(
        repo_id=MSMARCO_XI_DATASET,
        filename=filename,
        repo_type="dataset",
    )
    
    parquet_file = pq.ParquetFile(local_path)

    seen: set[str] = set()
    yielded = 0
    position = 0
    
    for batch in parquet_file.iter_batches(batch_size=1000):
        batch_dict = batch.to_pydict()
        keys = list(batch_dict.keys())
        num_rows = len(batch_dict[keys[0]]) if keys else 0
        
        for i in range(num_rows):
            raw = {k: batch_dict[k][i] for k in keys}
            record = msmarco_row_to_record(raw, language, record_id=str(position), english=english)
            position += 1
            
            if require_answer and not record.answer.strip():
                continue
            if dedup_passages:
                deduped = _dedup_record(record, seen)
                if deduped is None:
                    continue
                record = deduped
                
            yield record
            yielded += 1
            if limit is not None and yielded >= limit:
                return


def load_huggingface_slice(
    split: str = "train",
    limit: int = 100,
    default_language: str = "en",
    name: str = "en",
) -> tuple[SourceRecord, ...]:
    """Backwards-compatible eager loader — now reads MSMARCO-XI (was ms_marco v1.1)."""
    language = name or default_language
    return tuple(iter_msmarco_records(language, split=split, limit=limit))

