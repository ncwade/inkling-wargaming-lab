#!/usr/bin/env python3
"""Convert Unsloth Inkling-2-Mini LoRA adapter to llama.cpp GGUF format."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

DEFAULT_BASE_SNAPSHOT = Path(
    "/root/.cache/huggingface/hub/"
    "models--unsloth--Inkling-2-Mini-unsloth-bnb-4bit/snapshots/"
    "22035f8bf3fd71a588d78591f8b3ec45c0994524"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--outfile", type=Path, required=True)
    parser.add_argument("--base-snapshot", type=Path, default=DEFAULT_BASE_SNAPSHOT)
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("/llama-cpp"))
    parser.add_argument("--max-seq-len", type=int, default=6144)
    args = parser.parse_args()

    import unsloth  # noqa: F401 - must be imported before torch/transformers/peft
    from safetensors.torch import save_file
    import torch
    from unsloth import FastLanguageModel
    from unsloth.models.inkling2 import inkling2_lora_gguf_adapter

    if not args.adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_dir}")
    if not args.base_snapshot.is_dir():
        raise FileNotFoundError(f"Base snapshot directory not found: {args.base_snapshot}")

    print(f"Loading Inkling-2-Mini adapter from {args.adapter_dir}...", flush=True)
    model, _ = FastLanguageModel.from_pretrained(
        model_name=str(args.adapter_dir),
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )

    converted_dir: str | None = None
    temp_base = Path(tempfile.mkdtemp(prefix="inkling2-base-cfg-"))
    try:
        print("Converting PEFT Inkling2 weights for llama.cpp...", flush=True)
        converted_dir = inkling2_lora_gguf_adapter(model, str(args.adapter_dir))
        print(f"Prepared llama.cpp adapter staging dir: {converted_dir}", flush=True)

        # Stage base config.json (quantization_config stripped) + tokenizer/jinja files
        cfg_src = args.base_snapshot / "config.json"
        cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
        cfg.pop("quantization_config", None)
        if isinstance(cfg.get("text_config"), dict):
            cfg["text_config"].pop("quantization_config", None)
        (temp_base / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        for item in args.base_snapshot.iterdir():
            if item.name in (
                "config.json",
                "hf_quant_config.json",
                "model.safetensors.index.json",
                "model.safetensors",
            ) or item.suffix == ".safetensors":
                continue
            dst = temp_base / item.name
            if item.is_dir():
                dst.symlink_to(item.resolve(), target_is_directory=True)
            elif item.is_file() and item.suffix in (".json", ".jinja", ".model", ".txt"):
                shutil.copy2(item, dst)

        # convert_lora_to_gguf.py subclasses Inkling2LoopModel whose dequant_model() validates base
        # shards; provide a minimal bfloat16 placeholder instead of bnb-4bit packed shards since
        # LoraModel only reads tensors from the converted LoRA adapter directory.
        save_file(
            {"model.llm.embed_tokens.weight": torch.zeros((1, 1), dtype=torch.bfloat16)},
            str(temp_base / "model.safetensors"),
            metadata={"format": "pt"},
        )

        args.outfile.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        gguf_py = str(args.llama_cpp_dir / "gguf-py")
        env["PYTHONPATH"] = f"{gguf_py}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else gguf_py

        cmd = [
            sys.executable,
            str(args.llama_cpp_dir / "convert_lora_to_gguf.py"),
            "--base",
            str(temp_base),
            "--outtype",
            "f16",
            "--outfile",
            str(args.outfile),
            converted_dir,
        ]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)

        if not args.outfile.is_file() or args.outfile.stat().st_size == 0:
            raise RuntimeError(f"GGUF output missing or empty: {args.outfile}")
        size_mb = args.outfile.stat().st_size / (1024 * 1024)
        print(f"Successfully wrote {args.outfile} ({size_mb:.1f} MiB)", flush=True)
        return 0
    finally:
        if converted_dir:
            shutil.rmtree(converted_dir, ignore_errors=True)
        shutil.rmtree(temp_base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
