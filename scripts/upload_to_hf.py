#!/usr/bin/env python3
"""Upload quantized GGUF, optional PEFT adapter, and Model Card to Hugging Face Hub."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys


def _fmt_size(path: Path) -> str:
    if path.is_file():
        b = path.stat().st_size
    elif path.is_dir():
        b = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    else:
        return "missing"
    if b >= 1024**3:
        return f"{b / (1024**3):.2f} GiB"
    if b >= 1024**2:
        return f"{b / (1024**2):.1f} MiB"
    return f"{b} B"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upload Inkling-2-Mini-Wargaming artifacts to Hugging Face Hub.")
    parser.add_argument("--repo-id", required=True, help="Target HF repo, e.g. ncwade/Inkling-2-Mini-Wargaming")
    parser.add_argument("--gguf", type=Path, default=None, help="Path to merged quantized GGUF file")
    parser.add_argument("--lora-gguf", type=Path, default=None, help="Optional F16 LoRA GGUF file")
    parser.add_argument("--lora-dir", type=Path, default=None, help="Optional PEFT adapter directory")
    parser.add_argument(
        "--model-card",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "model-card" / "README.md",
        help="Path to README.md model card",
    )
    parser.add_argument("--private", action="store_true", help="Create repo as private")
    parser.add_argument("--dry-run", action="store_true", help="Print planned uploads without contacting Hugging Face")
    args = parser.parse_args(argv)

    if not args.model_card.is_file():
        raise FileNotFoundError(f"Model card not found: {args.model_card}")
    if args.gguf is not None and not args.gguf.is_file():
        raise FileNotFoundError(f"GGUF file not found: {args.gguf}")
    if args.lora_gguf is not None and not args.lora_gguf.is_file():
        raise FileNotFoundError(f"LoRA GGUF file not found: {args.lora_gguf}")
    if args.lora_dir is not None and not args.lora_dir.is_dir():
        raise FileNotFoundError(f"PEFT adapter dir not found: {args.lora_dir}")

    planned: list[tuple[str, Path, str]] = [
        ("README.md", args.model_card, _fmt_size(args.model_card)),
    ]
    if args.gguf is not None:
        planned.append((args.gguf.name, args.gguf, _fmt_size(args.gguf)))
    if args.lora_gguf is not None:
        planned.append((args.lora_gguf.name, args.lora_gguf, _fmt_size(args.lora_gguf)))
    if args.lora_dir is not None:
        planned.append(("adapter/", args.lora_dir, _fmt_size(args.lora_dir)))

    if args.dry_run:
        print(f"Dry-run upload plan for https://huggingface.co/{args.repo_id} (private={args.private}):")
        for remote_path, local_path, size_str in planned:
            print(f"  - {remote_path} <- {local_path} ({size_str})")
        return 0

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        print(
            "Error: huggingface_hub is not installed in this Python environment. "
            "Install it (`pip install huggingface_hub`) or run inside the ROCm training container.",
            file=sys.stderr,
        )
        return 2

    api = HfApi()
    try:
        who = api.whoami()
        print(f"Authenticated on Hugging Face as: {who.get('name') or who}", flush=True)
    except Exception as exc:
        print(
            f"Error: Hugging Face authentication required ({exc}). "
            "Run `hf auth login` / `huggingface-cli login` or set HF_TOKEN before uploading.",
            file=sys.stderr,
        )
        return 2

    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    for remote_path, local_path, size_str in planned:
        print(f"Uploading {remote_path} ({size_str})...", flush=True)
        if local_path.is_dir():
            api.upload_folder(
                folder_path=str(local_path),
                path_in_repo=remote_path.rstrip("/"),
                repo_id=args.repo_id,
                repo_type="model",
            )
        else:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_path,
                repo_id=args.repo_id,
                repo_type="model",
            )
    print(f"Done: https://huggingface.co/{args.repo_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
