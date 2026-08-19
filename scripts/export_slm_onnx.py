"""Export a fine-tuned seq2seq SLM (mT5-small / IndicBART) to INT8 ONNX for CPU serve.

Run after ``notebooks/train_slm.ipynb`` produces a fine-tuned checkpoint. Produces
a directory that :class:`hhgoa_voice_rag.llm.OnnxSeq2SeqGenerator` loads directly
(it uses ``optimum.onnxruntime.ORTModelForSeq2SeqLM.from_pretrained``):

    python scripts/export_slm_onnx.py --model <checkpoint> --out models/slm-onnx

Steps: export FP32 ONNX via optimum, then dynamic INT8 quantization (avx512_vnni)
of every ONNX graph produced (encoder + decoder variants), copying tokenizer +
config so the serve directory is self-contained.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def export_fp32(model_id: str, fp32_dir: Path) -> None:
    from optimum.onnxruntime import ORTModelForSeq2SeqLM
    from transformers import AutoTokenizer

    print(f"Exporting {model_id} -> ONNX (fp32) at {fp32_dir} ...")
    model = ORTModelForSeq2SeqLM.from_pretrained(model_id, export=True)
    model.save_pretrained(fp32_dir)
    AutoTokenizer.from_pretrained(model_id).save_pretrained(fp32_dir)


def quantize_int8(fp32_dir: Path, int8_dir: Path) -> None:
    from optimum.onnxruntime import ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig

    int8_dir.mkdir(parents=True, exist_ok=True)
    qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)

    onnx_files = sorted(p.name for p in fp32_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx graphs found in {fp32_dir}")
    print(f"Quantizing {len(onnx_files)} ONNX graph(s) to INT8: {onnx_files}")
    for file_name in onnx_files:
        quantizer = ORTQuantizer.from_pretrained(fp32_dir, file_name=file_name)
        quantizer.quantize(save_dir=int8_dir, quantization_config=qconfig)

    # Ship tokenizer + model/generation configs alongside the quantized graphs so
    # the serve directory is self-contained (OnnxSeq2SeqGenerator reads config.json).
    for pattern in ("*.json", "*.model", "*.txt", "spiece.model", "tokenizer.json"):
        for src in fp32_dir.glob(pattern):
            dest = int8_dir / src.name
            if not dest.exists():
                shutil.copy2(src, dest)


def sanity_check(int8_dir: Path) -> None:
    from hhgoa_voice_rag.llm import OnnxSeq2SeqGenerator  # noqa: F401  (import-time load)

    print("Loading exported INT8 model for a sanity check ...")
    generator = OnnxSeq2SeqGenerator(int8_dir, warmup=True)
    text = generator._run(
        "query: what is a rag system\ncontext: A retrieval augmented generation system "
        "retrieves passages then generates a grounded answer.",
        16,
    )
    print(f"Sanity output: {text!r}")


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    parser = argparse.ArgumentParser(description="Export a fine-tuned SLM to INT8 ONNX.")
    parser.add_argument("--model", required=True, help="Path/hub id of the fine-tuned checkpoint")
    parser.add_argument("--out", type=Path, default=Path("models/slm-onnx"))
    parser.add_argument("--fp32-dir", type=Path, default=None, help="Where to stage fp32 ONNX")
    parser.add_argument("--skip-quantize", action="store_true", help="Keep fp32 ONNX only")
    parser.add_argument("--check", action="store_true", help="Run a load + decode sanity check")
    args = parser.parse_args()

    fp32_dir = args.fp32_dir or (args.out.parent / f"{args.out.name}-fp32")
    export_fp32(args.model, fp32_dir)

    if args.skip_quantize:
        args.out.mkdir(parents=True, exist_ok=True)
        for src in fp32_dir.iterdir():
            shutil.copy2(src, args.out / src.name)
    else:
        quantize_int8(fp32_dir, args.out)

    print(f"Exported SLM ONNX -> {args.out}. Set SLM_ONNX_DIR={args.out} for serving.")
    if args.check:
        sanity_check(args.out)


if __name__ == "__main__":
    main()
