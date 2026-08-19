"""Build the (input -> gold answer) fine-tuning dataset for the answer-synthesis SLM.

Streams ai4bharat/MSMARCO-XI per language, keeps records that have a non-empty
gold answer AND at least one ``is_selected`` passage, and writes JSONL where each
line is::

    {"input": "query: ...\\ncontext: <selected passages>", "target": "<gold answer>",
     "language": "hi"}

``input`` is produced by :func:`hhgoa_voice_rag.llm.format_slm_input` — the exact
string the served SLM sees — so training and serving share one distribution.

Run on Kaggle/Colab (see ``notebooks/train_slm.ipynb``); the train split feeds
fine-tuning and the validation split feeds greedy eval.
"""
from __future__ import annotations

import argparse
import json
import sys
from hashlib import blake2b
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hhgoa_voice_rag.ingest import iter_msmarco_records
from hhgoa_voice_rag.llm import format_slm_input


def selected_passages(record) -> list[str]:
    """Return the gold (is_selected) passages in the record's primary language."""
    passages = []
    for index, flag in enumerate(record.selected):
        if flag and index < len(record.translated_passages):
            text = record.translated_passages[index]
            if text and text.strip():
                passages.append(text)
    return passages


def build_split(
    languages: list[str],
    split: str,
    per_lang: int,
    max_target_chars: int,
    handle,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for language in languages:
        seen_queries: set[str] = set()
        written = 0
        # dedup_passages=False keeps is_selected aligned with the answer.
        for record in iter_msmarco_records(
            language, split=split, require_answer=True, dedup_passages=False
        ):
            passages = selected_passages(record)
            if not passages or not record.query.strip():
                continue
            query_key = blake2b(record.query.strip().lower().encode("utf-8"), digest_size=12).hexdigest()
            if query_key in seen_queries:
                continue
            seen_queries.add(query_key)

            target = record.answer.strip()[:max_target_chars]
            row = {
                "input": format_slm_input(record.query, passages),
                "target": target,
                "language": language,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
            if written >= per_lang:
                break
        counts[language] = written
        print(f"[{split}:{language}] wrote {written} examples")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the SLM fine-tuning dataset from MSMARCO-XI.")
    parser.add_argument("--langs", default="en,hi,mr", help="Comma-separated language codes")
    parser.add_argument("--train-per-lang", type=int, default=20_000)
    parser.add_argument("--val-per-lang", type=int, default=1_000)
    parser.add_argument("--max-target-chars", type=int, default=400)
    parser.add_argument("--out", type=Path, default=Path("data/slm"))
    args = parser.parse_args()

    languages = [lang.strip() for lang in args.langs.split(",") if lang.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = {"languages": languages, "max_target_chars": args.max_target_chars, "splits": {}}
    plan = [("train", args.train_per_lang, "train.jsonl"), ("validation", args.val_per_lang, "val.jsonl")]
    for split, per_lang, filename in plan:
        with (args.out / filename).open("w", encoding="utf-8") as handle:
            counts = build_split(languages, split, per_lang, args.max_target_chars, handle)
        manifest["splits"][split] = {"file": filename, "counts": counts, "total": sum(counts.values())}

    (args.out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done. Dataset written to {args.out} (train.jsonl / val.jsonl).")


if __name__ == "__main__":
    main()
