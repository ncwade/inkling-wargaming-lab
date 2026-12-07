#!/usr/bin/env python3
"""Merge Unsloth Inkling-2-Mini LoRA adapter into BF16 safetensors and convert to BF16 GGUF."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--bf16-gguf", type=Path, required=True)
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("/llama-cpp"))
    parser.add_argument("--max-seq-len", type=int, default=6144)
    args = parser.parse_args()

    import unsloth  # noqa: F401 - must be imported before torch/transformers/peft
    import torch
    from unsloth import FastLanguageModel
    from unsloth.models.inkling2 import save_inkling2_merged_16bit

    if not args.adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_dir}")

    print(f"Loading Inkling-2-Mini adapter from {args.adapter_dir}...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.adapter_dir),
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )

    args.merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"Merging LoRA into 16-bit safetensors at {args.merged_dir}...", flush=True)
    save_inkling2_merged_16bit(model, tokenizer, str(args.merged_dir))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    args.bf16_gguf.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    gguf_py = str(args.llama_cpp_dir / "gguf-py")
    env["PYTHONPATH"] = f"{gguf_py}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else gguf_py

    cmd = [
        sys.executable,
        str(args.llama_cpp_dir / "convert_hf_to_gguf.py"),
        "--outtype",
        "bf16",
        "--outfile",
        str(args.bf16_gguf),
        str(args.merged_dir),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)

    if not args.bf16_gguf.is_file() or args.bf16_gguf.stat().st_size == 0:
        raise RuntimeError(f"BF16 GGUF missing or empty: {args.bf16_gguf}")
    size_gib = args.bf16_gguf.stat().st_size / (1024**3)
    print(f"Successfully wrote {args.bf16_gguf} ({size_gib:.2f} GiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
