#!/usr/bin/env python3
"""Local Unsloth ROCm QLoRA trainer + merger for Inkling-2-Mini on AMD Strix Halo (gfx1151)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True,garbage_collection_threshold:0.8")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True,garbage_collection_threshold:0.8")


def render_inkling_chat(
    tokenizer,
    messages: list[dict],
    reasoning_effort: str = "low",
    tools: list[dict] | None = None,
) -> str:
    """Render messages via Inkling-2-Mini chat_template.jinja with explicit reasoning_effort and optional tools."""
    kwargs: dict = {
        "tokenize": False,
        "add_generation_prompt": False,
        "reasoning_effort": reasoning_effort,
    }
    if tools:
        kwargs["tools"] = tools
    return tokenizer.apply_chat_template(messages, **kwargs)


def mask_inkling_assistant_labels(
    input_ids: list[int],
    model_start_id: int,
    model_end_id: int,
    pad_id: int | None = None,
) -> list[int]:
    """Mask every non-assistant span (system, user, tool_declare, and <|message_tool|>) to -100.

    Matches Inkling-2's `chat_template.jinja`, where each assistant turn starts at
    `<|message_model|>` and finishes at `<|content_model_end_sampling|>`. The opening
    `<|message_model|>` token itself stays masked to match Unsloth response-only masking,
    while every generated token through `<|content_model_end_sampling|>` inclusive is kept.
    """
    labels = [-100] * len(input_ids)
    in_assistant = False
    for idx, tok in enumerate(input_ids):
        if pad_id is not None and tok == pad_id:
            in_assistant = False
            continue
        if not in_assistant:
            if tok == model_start_id:
                in_assistant = True
            continue
        labels[idx] = tok
        if tok == model_end_id:
            in_assistant = False
    return labels


def build_dpo_assistant_message(comp: dict) -> dict:
    """Construct an assistant completion message supporting optional reasoning_content and tool_calls."""
    msg: dict = {
        "role": "assistant",
        "content": comp.get("content") or "",
    }
    if comp.get("reasoning_content"):
        msg["reasoning_content"] = comp["reasoning_content"]
    if comp.get("tool_calls"):
        msg["tool_calls"] = comp["tool_calls"]
    return msg


def collate_tokenized_sft_batch(
    features: list[dict],
    pad_token_id: int,
) -> dict:
    """Pad variable-length pre-masked SFT examples with -100 on label padding."""
    import torch

    max_len = max(len(f["input_ids"]) for f in features)
    input_ids_batch = []
    attn_batch = []
    labels_batch = []
    for f in features:
        pad_n = max_len - len(f["input_ids"])
        input_ids_batch.append(list(f["input_ids"]) + [pad_token_id] * pad_n)
        attn_batch.append(list(f["attention_mask"]) + [0] * pad_n)
        labels_batch.append(list(f["labels"]) + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
        "attention_mask": torch.tensor(attn_batch, dtype=torch.long),
        "labels": torch.tensor(labels_batch, dtype=torch.long),
    }


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "sft", "dpo", "all"], default="smoke")
    parser.add_argument("--model", default="unsloth/Inkling-2-Mini-unsloth-bnb-4bit")
    parser.add_argument("--data-dir", type=Path, default=Path("/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/pilot"))
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument("--smoke-steps", type=int, default=5)
    parser.add_argument("--sft-epochs", type=float, default=2.0)
    parser.add_argument("--dpo-epochs", type=float, default=1.0)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--sft-lr", type=float, default=1e-4)
    parser.add_argument("--sft-adapter", type=Path, default=None)
    parser.add_argument("--dpo-lora-scope", choices=["attn", "all"], default="all")
    parser.add_argument("--dpo-lr", type=float, default=5e-6)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--dpo-max-steps", type=int, default=-1)
    parser.add_argument("--dpo-eval-steps", type=int, default=0)
    parser.add_argument("--dpo-save-steps", type=int, default=25)
    parser.add_argument("--max-thought-bloat", type=int, default=-1)
    parser.add_argument(
        "--precompute-ref-log-probs",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--ref-logps-cache", type=Path, default=None)
    parser.add_argument("--dpo-resume-adapter", type=Path, default=None)
    parser.add_argument("--dpo-resume-step", type=int, default=0)
    parser.add_argument("--resume-from-checkpoint", default=None)
    args = parser.parse_args()

    import unsloth  # noqa: F401 - must be imported before torch/trl/transformers/peft
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    class RocmFragmentationGuardCallback(TrainerCallback):
        """Release cached ROCm segments when reserved-minus-allocated exceeds 1.5 GiB."""

        _THRESHOLD_BYTES = int(1.5 * (1024 ** 3))

        def _maybe_empty_cache(self) -> None:
            if not torch.cuda.is_available():
                return
            unallocated = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if unallocated > self._THRESHOLD_BYTES:
                torch.cuda.empty_cache()

        def on_substep_end(self, args, state, control, **kwargs):
            self._maybe_empty_cache()

        def on_step_end(self, args, state, control, **kwargs):
            self._maybe_empty_cache()

    print(
        f"PyTorch={torch.__version__} CUDA/ROCm={torch.cuda.is_available()} "
        f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        flush=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    load_adapter = (
        args.dpo_resume_adapter
        if (args.stage == "dpo" and args.dpo_resume_adapter is not None)
        else args.sft_adapter
    )
    if load_adapter is not None:
        if not load_adapter.is_dir():
            raise FileNotFoundError(f"Adapter directory not found: {load_adapter}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(load_adapter),
            max_seq_length=args.max_seq_len,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
        if args.stage in ("smoke", "sft", "all"):
            trainable_lora_params = 0
            for name, param in model.named_parameters():
                is_lora = "lora_" in name and ".ref." not in name
                param.requires_grad_(is_lora)
                if is_lora:
                    trainable_lora_params += param.numel()
            assert trainable_lora_params > 0, (
                f"Expected > 0 trainable LoRA parameters when warm-starting from {load_adapter}"
            )
            print(
                f"Warm-starting SFT from {load_adapter}: trainable_lora_params={trainable_lora_params}",
                flush=True,
            )
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            max_seq_length=args.max_seq_len,
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=32,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
            max_seq_length=args.max_seq_len,
        )

    def prep_sft(rows: list[dict], *, mask_tools: bool) -> Dataset:
        if not mask_tools:
            texts = [
                render_inkling_chat(
                    tokenizer,
                    r["messages"],
                    reasoning_effort=r.get("reasoning_effort", "low"),
                    tools=r.get("tools"),
                )
                for r in rows
            ]
            return Dataset.from_dict({"text": texts})

        base_tok = getattr(tokenizer, "tokenizer", tokenizer)
        start_id = base_tok.convert_tokens_to_ids("<|message_model|>")
        end_id = base_tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
        if start_id is None or start_id < 0 or end_id is None or end_id < 0:
            raise RuntimeError("Missing <|message_model|> or <|content_model_end_sampling|> special tokens")
        pad_id = getattr(base_tok, "pad_token_id", None)
        all_ids: list[list[int]] = []
        all_attn: list[list[int]] = []
        all_labels: list[list[int]] = []
        for idx, r in enumerate(rows):
            rendered = render_inkling_chat(
                tokenizer,
                r["messages"],
                reasoning_effort=r.get("reasoning_effort", "low"),
                tools=r.get("tools"),
            )
            ids = base_tok.encode(rendered, add_special_tokens=False)
            if len(ids) > args.max_seq_len:
                ids = ids[: args.max_seq_len]
            labels = mask_inkling_assistant_labels(ids, start_id, end_id, pad_id=pad_id)
            assert any(tok_lbl != -100 for tok_lbl in labels), (
                f"SFT row {idx} has zero unmasked assistant tokens after masking"
            )
            all_ids.append(ids)
            all_attn.append([1] * len(ids))
            all_labels.append(labels)
        return Dataset.from_dict(
            {
                "input_ids": all_ids,
                "attention_mask": all_attn,
                "labels": all_labels,
            }
        )

    if args.stage in ("smoke", "sft", "all"):
        sft_rows = load_jsonl(args.data_dir / "sft_train.jsonl")
        sft_val_rows = load_jsonl(args.data_dir / "sft_val.jsonl")
        has_tool_turns = any(
            bool(r.get("tools")) or any(m.get("role") == "tool" for m in r.get("messages", []))
            for r in sft_rows + sft_val_rows
        )
        train_ds = prep_sft(sft_rows[:16] if args.stage == "smoke" else sft_rows, mask_tools=has_tool_turns)
        val_ds = prep_sft(sft_val_rows[:8] if args.stage == "smoke" else sft_val_rows, mask_tools=has_tool_turns)
        sft_out = args.output_dir / ("smoke" if args.stage == "smoke" else "sft")
        cfg = SFTConfig(
            output_dir=str(sft_out),
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=1 if args.stage == "smoke" else args.grad_accum,
            max_steps=args.smoke_steps if args.stage == "smoke" else -1,
            num_train_epochs=1.0 if args.stage == "smoke" else args.sft_epochs,
            learning_rate=args.sft_lr,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,
            max_grad_norm=1.0,
            weight_decay=0.01,
            optim="adamw_8bit",
            bf16=True,
            logging_steps=1 if args.stage == "smoke" else args.logging_steps,
            save_strategy="steps" if args.stage != "smoke" else "no",
            save_steps=args.save_steps,
            save_total_limit=3,
            eval_strategy="epoch" if args.stage != "smoke" else "no",
            dataset_text_field="text",
            dataset_kwargs={"skip_prepare_dataset": True} if has_tool_turns else None,
            remove_unused_columns=False if has_tool_turns else True,
            max_length=args.max_seq_len,
            packing=False,
            torch_empty_cache_steps=1,
            report_to="none",
        )
        if has_tool_turns:
            base_tok = getattr(tokenizer, "tokenizer", tokenizer)
            pad_tok_id = base_tok.pad_token_id if base_tok.pad_token_id is not None else 0
            trainer = SFTTrainer(
                model=model,
                processing_class=tokenizer,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                data_collator=lambda feats: collate_tokenized_sft_batch(feats, pad_tok_id),
                callbacks=[RocmFragmentationGuardCallback()],
                args=cfg,
            )
        else:
            trainer = SFTTrainer(
                model=model,
                processing_class=tokenizer,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                callbacks=[RocmFragmentationGuardCallback()],
                args=cfg,
            )
            trainer = train_on_responses_only(
                trainer,
                instruction_part="<|message_user|><|content_text|>",
                response_part="<|message_model|>",
            )
        stats = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        print(
            f"SFT ({args.stage}) complete in {time.monotonic() - t0:.1f}s: "
            f"metrics={stats.metrics} peak_mem_gb={torch.cuda.max_memory_allocated() / (1024**3):.2f}",
            flush=True,
        )
        if args.stage == "smoke":
            return 0
        model.save_pretrained(str(sft_out / "adapter"))
        tokenizer.save_pretrained(str(sft_out / "adapter"))

    def configure_dpo_lora_scope(target_model, scope: str) -> dict[str, int]:
        """Enable gradients on attention-only or all default LoRA parameters (never ref)."""
        attn_trainable = 0
        moe_trainable = 0
        other_trainable = 0
        total_trainable = 0
        for name, param in target_model.named_parameters():
            is_default_lora = "lora_" in name and ".ref." not in name
            if scope == "attn":
                trainable = is_default_lora and ".self_attn." in name
            else:
                trainable = is_default_lora
            param.requires_grad_(trainable)
            if trainable:
                n = param.numel()
                total_trainable += n
                if ".self_attn." in name:
                    attn_trainable += n
                elif ".mlp.experts." in name or ".gate_proj." in name:
                    moe_trainable += n
                else:
                    other_trainable += n
        return {
            "attn_trainable_params": attn_trainable,
            "moe_trainable_params": moe_trainable,
            "other_trainable_params": other_trainable,
            "total_trainable_params": total_trainable,
        }

    if args.stage in ("dpo", "all"):
        import bitsandbytes as bnb
        import torch.nn.functional as F
        from transformers import get_cosine_schedule_with_warmup

        base_tok = getattr(tokenizer, "tokenizer", tokenizer)
        dpo_rows = load_jsonl(args.data_dir / "dpo_train.jsonl")
        dpo_val_rows = load_jsonl(args.data_dir / "dpo_val.jsonl")

        if args.max_thought_bloat >= 0 and args.dpo_max_steps <= 0:
            keep_rows = [r for r in dpo_rows if r.get("reason") != "synthetic:thought_bloat"]
            bloat_rows = [r for r in dpo_rows if r.get("reason") == "synthetic:thought_bloat"]
            by_effort: dict[str, list[dict]] = {}
            for r in bloat_rows:
                by_effort.setdefault(r.get("reasoning_effort", "low"), []).append(r)
            rng_strat = random.Random(3407)
            sampled_bloat: list[dict] = []
            eff_keys = sorted(by_effort.keys())
            if eff_keys and args.max_thought_bloat > 0:
                base_q, rem = divmod(args.max_thought_bloat, len(eff_keys))
                for idx_e, ek in enumerate(eff_keys):
                    bucket = list(by_effort[ek])
                    rng_strat.shuffle(bucket)
                    take = base_q + (1 if idx_e < rem else 0)
                    sampled_bloat.extend(bucket[:take])
            dpo_rows = keep_rows + sampled_bloat
            reason_counts: dict[str, int] = {}
            effort_counts: dict[str, int] = {}
            for r in dpo_rows:
                reason_counts[r.get("reason", "unknown")] = reason_counts.get(r.get("reason", "unknown"), 0) + 1
                effort_counts[r.get("reasoning_effort", "low")] = effort_counts.get(r.get("reasoning_effort", "low"), 0) + 1
            print(
                f"Stratified DPO train rows ({len(dpo_rows)} total, max_thought_bloat={args.max_thought_bloat}): "
                f"efforts={effort_counts} reasons={reason_counts}",
                flush=True,
            )

        def tokenize_dpo_rows(rows: list[dict]) -> list[dict]:
            examples = []
            for idx, r in enumerate(rows):
                effort = r.get("reasoning_effort", "low")
                row_tools = r.get("tools")
                prompt_kwargs: dict = {
                    "tokenize": False,
                    "add_generation_prompt": True,
                    "reasoning_effort": effort,
                }
                prefix_kwargs: dict = {
                    "tokenize": False,
                    "add_generation_prompt": False,
                    "reasoning_effort": effort,
                }
                if row_tools:
                    prompt_kwargs["tools"] = row_tools
                    prefix_kwargs["tools"] = row_tools
                prompt_text = tokenizer.apply_chat_template(r["prompt_messages"], **prompt_kwargs)
                no_gen_prefix = tokenizer.apply_chat_template(r["prompt_messages"], **prefix_kwargs)

                def encode_completion(comp: dict) -> tuple[list[int], list[int]]:
                    msg = build_dpo_assistant_message(comp)
                    full_text = tokenizer.apply_chat_template(
                        r["prompt_messages"] + [msg],
                        **prefix_kwargs,
                    )
                    p_ids = base_tok.encode(prompt_text, add_special_tokens=False)
                    f_ids = base_tok.encode(full_text, add_special_tokens=False)
                    if f_ids[: len(p_ids)] == p_ids:
                        c_ids = f_ids[len(p_ids) :]
                    else:
                        comp_text = (
                            full_text[len(prompt_text) :]
                            if full_text.startswith(prompt_text)
                            else full_text[len(no_gen_prefix) :]
                        )
                        c_ids = base_tok.encode(comp_text, add_special_tokens=False)
                    return p_ids, c_ids

                prompt_ids, chosen_ids = encode_completion(r["chosen"])
                prompt_ids_r, rejected_ids = encode_completion(r["rejected"])
                if len(prompt_ids_r) != len(prompt_ids):
                    prompt_ids = prompt_ids[: min(len(prompt_ids), len(prompt_ids_r))]
                assert len(chosen_ids) > 0 and len(rejected_ids) > 0, (
                    f"Empty completion at DPO row {idx}"
                )
                max_comp = max(len(chosen_ids), len(rejected_ids))
                if len(prompt_ids) + max_comp > args.max_seq_len:
                    keep_p = max(1, args.max_seq_len - max_comp)
                    prompt_ids = prompt_ids[-keep_p:]
                    if len(prompt_ids) + len(chosen_ids) > args.max_seq_len:
                        chosen_ids = chosen_ids[: args.max_seq_len - len(prompt_ids)]
                    if len(prompt_ids) + len(rejected_ids) > args.max_seq_len:
                        rejected_ids = rejected_ids[: args.max_seq_len - len(prompt_ids)]
                examples.append(
                    {
                        "idx": idx,
                        "prompt_ids": prompt_ids,
                        "chosen_ids": chosen_ids,
                        "rejected_ids": rejected_ids,
                        "max_total_len": len(prompt_ids) + max(len(chosen_ids), len(rejected_ids)),
                    }
                )
            return examples

        train_examples = tokenize_dpo_rows(dpo_rows)
        val_examples = tokenize_dpo_rows(dpo_val_rows)

        if args.dpo_max_steps > 0:
            # Worst-case stress test: sort descending by total token length
            smoke_train_n = max(4, args.dpo_max_steps * args.grad_accum)
            train_examples = sorted(
                train_examples, key=lambda ex: ex["max_total_len"], reverse=True
            )[:smoke_train_n]
            val_examples = sorted(
                val_examples, key=lambda ex: ex["max_total_len"], reverse=True
            )[:2]
            print(
                f"Smoke mode worst-case lengths: train={[e['max_total_len'] for e in train_examples]} "
                f"val={[e['max_total_len'] for e in val_examples]}",
                flush=True,
            )

        device = next(model.parameters()).device

        def seq_logprob(target_model, prompt_ids: list[int], comp_ids: list[int]) -> torch.Tensor:
            p_len = len(prompt_ids)
            c_len = len(comp_ids)
            full_ids = prompt_ids + comp_ids
            ids = torch.tensor([full_ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = target_model(
                    input_ids=ids,
                    use_cache=False,
                    logits_to_keep=c_len + 1,
                )
            shift_logits = out.logits[0, :c_len, :]
            target_ids = ids[0, p_len:]
            return -F.cross_entropy(shift_logits.float(), target_ids, reduction="sum")

        def compute_fingerprint() -> str:
            h = hashlib.sha256()
            h.update(f"{args.sft_adapter}|{args.max_seq_len}|{len(train_examples)}|{len(val_examples)}".encode())
            for split_name, exs in (("train", train_examples), ("val", val_examples)):
                h.update(split_name.encode())
                for ex in exs:
                    h.update(
                        f"{len(ex['prompt_ids'])}:{len(ex['chosen_ids'])}:{len(ex['rejected_ids'])}:".encode()
                    )
                    h.update(bytes(str(ex["prompt_ids"][:8] + ex["chosen_ids"][:8] + ex["rejected_ids"][:8]), "utf-8"))
            return h.hexdigest()

        def compute_ref_split(exs: list[dict], split_label: str) -> list[tuple[float, float]]:
            out_pairs: list[tuple[float, float]] = []
            t_ref = time.monotonic()
            model.eval()
            with torch.no_grad():
                for i, ex in enumerate(exs, start=1):
                    rw = float(seq_logprob(model, ex["prompt_ids"], ex["chosen_ids"]).item())
                    rl = float(seq_logprob(model, ex["prompt_ids"], ex["rejected_ids"]).item())
                    out_pairs.append((rw, rl))
                    if i % 20 == 0 or i == len(exs):
                        elapsed = time.monotonic() - t_ref
                        print(
                            f"Ref logps [{split_label}] {i}/{len(exs)} "
                            f"({elapsed / i:.2f}s/pair, elapsed={elapsed:.1f}s)",
                            flush=True,
                        )
            return out_pairs

        fp = compute_fingerprint()
        ref_train: list[tuple[float, float]] | None = None
        ref_val: list[tuple[float, float]] | None = None
        if args.ref_logps_cache is not None and args.ref_logps_cache.is_file():
            cached = json.loads(args.ref_logps_cache.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fp:
                ref_train = [tuple(x) for x in cached["train"]]
                ref_val = [tuple(x) for x in cached["val"]]
                print(f"Loaded cached ref logps from {args.ref_logps_cache} (fp={fp[:12]})", flush=True)

        if ref_train is None or ref_val is None:
            if args.dpo_resume_adapter is not None:
                raise RuntimeError(
                    f"Ref logps cache miss ({args.ref_logps_cache}, fp={fp[:12]}) while resuming from {args.dpo_resume_adapter}; "
                    "refusing to recompute ref logps from a partially DPO-trained checkpoint."
                )
            ref_t0 = time.monotonic()
            ref_train = compute_ref_split(train_examples, "train")
            ref_val = compute_ref_split(val_examples, "val")
            print(f"Ref logps precomputed in {time.monotonic() - ref_t0:.1f}s", flush=True)
            if args.ref_logps_cache is not None:
                args.ref_logps_cache.parent.mkdir(parents=True, exist_ok=True)
                tmp_cache = args.ref_logps_cache.with_suffix(".tmp")
                tmp_cache.write_text(
                    json.dumps(
                        {
                            "fingerprint": fp,
                            "train": ref_train,
                            "val": ref_val,
                        }
                    ),
                    encoding="utf-8",
                )
                os.replace(tmp_cache, args.ref_logps_cache)
                print(f"Saved ref logps cache to {args.ref_logps_cache}", flush=True)

        for ex, (rw, rl) in zip(train_examples, ref_train):
            ex["ref_chosen"] = rw
            ex["ref_rejected"] = rl
        for ex, (rw, rl) in zip(val_examples, ref_val):
            ex["ref_chosen"] = rw
            ex["ref_rejected"] = rl

        # Re-enable training + gradient checkpointing and enforce exact LoRA parameter scope
        FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
        post_scope = configure_dpo_lora_scope(model, args.dpo_lora_scope)
        print(f"DPO LoRA scope ({args.dpo_lora_scope}): {post_scope}", flush=True)
        assert post_scope["attn_trainable_params"] > 0, "Expected non-zero attention LoRA params"
        if args.dpo_lora_scope == "attn":
            assert post_scope["moe_trainable_params"] == 0, "Expected zero MoE trainable params in attn scope"

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.dpo_lr, weight_decay=0.01)

        if args.dpo_max_steps > 0:
            total_opt_steps = args.dpo_max_steps
            warmup_steps = 0
            epochs_to_run = 1
        else:
            steps_per_epoch = math.ceil(len(train_examples) / args.grad_accum)
            total_opt_steps = max(1, math.ceil(args.dpo_epochs * steps_per_epoch))
            warmup_steps = max(1, int(0.1 * total_opt_steps))
            epochs_to_run = max(1, math.ceil(args.dpo_epochs))

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_opt_steps,
        )

        def run_dpo_eval(exs: list[dict]) -> dict[str, float]:
            model.eval()
            tot_loss = 0.0
            tot_rc = 0.0
            tot_rr = 0.0
            tot_margin = 0.0
            tot_acc = 0.0
            with torch.no_grad():
                for ex in exs:
                    lp_w = float(seq_logprob(model, ex["prompt_ids"], ex["chosen_ids"]).item())
                    lp_l = float(seq_logprob(model, ex["prompt_ids"], ex["rejected_ids"]).item())
                    rc = args.dpo_beta * (lp_w - ex["ref_chosen"])
                    rr = args.dpo_beta * (lp_l - ex["ref_rejected"])
                    z = rc - rr
                    loss_val = -math.log(1.0 / (1.0 + math.exp(-z))) if z > -40 else -z
                    tot_loss += loss_val
                    tot_rc += rc
                    tot_rr += rr
                    tot_margin += z
                    tot_acc += 1.0 if rc > rr else 0.0
            n = max(1, len(exs))
            model.train()
            return {
                "eval_loss": round(tot_loss / n, 6),
                "eval_rewards/chosen": round(tot_rc / n, 6),
                "eval_rewards/rejected": round(tot_rr / n, 6),
                "eval_rewards/margins": round(tot_margin / n, 6),
                "eval_rewards/accuracies": round(tot_acc / n, 6),
            }

        dpo_out = args.output_dir / "dpo"
        dpo_out.mkdir(parents=True, exist_ok=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        dpo_t0 = time.monotonic()
        opt_step = 0
        running_loss = 0.0
        running_rc = 0.0
        running_rr = 0.0
        running_acc = 0.0
        running_count = 0
        step_history = []
        rng = random.Random(3407)
        log_every = 1 if args.dpo_max_steps > 0 else 5

        if args.dpo_resume_step > 0:
            if args.dpo_resume_step >= total_opt_steps:
                raise ValueError(f"--dpo-resume-step ({args.dpo_resume_step}) >= total_opt_steps ({total_opt_steps})")
            opt_step = args.dpo_resume_step
            for _ in range(args.dpo_resume_step):
                scheduler.step()
            print(
                f"Resuming DPO from {args.dpo_resume_adapter or args.sft_adapter} "
                f"at step {opt_step}/{total_opt_steps} (lr={scheduler.get_last_lr()[0]:.3e})",
                flush=True,
            )

        for epoch in range(epochs_to_run):
            epoch_examples = list(train_examples)
            if args.dpo_max_steps <= 0:
                rng.shuffle(epoch_examples)
            skip_pairs = args.dpo_resume_step * args.grad_accum if (epoch == 0 and args.dpo_resume_step > 0) else 0

            for win_start in range(skip_pairs, len(epoch_examples), args.grad_accum):
                if opt_step >= total_opt_steps:
                    break
                window = epoch_examples[win_start : win_start + args.grad_accum]
                eff_accum = len(window)
                win_t0 = time.monotonic()
                win_loss = 0.0
                win_rc = 0.0
                win_rr = 0.0
                win_acc = 0.0

                for ex in window:
                    p_ids = ex["prompt_ids"]
                    c_ids = ex["chosen_ids"]
                    r_ids = ex["rejected_ids"]
                    rw = ex["ref_chosen"]
                    rl = ex["ref_rejected"]

                    # Pass 1 (no grad): rejected logprob scalar for exact loss & sigmoid weight
                    with torch.no_grad():
                        lp_l_val = seq_logprob(model, p_ids, r_ids).detach()

                    # Pass 2 (grad): chosen forward + backward, freeing graph immediately
                    lp_w = seq_logprob(model, p_ids, c_ids)
                    rc_tensor = args.dpo_beta * (lp_w - rw)
                    rr_val = args.dpo_beta * (lp_l_val - rl)
                    z = rc_tensor - rr_val
                    loss_w = -F.logsigmoid(z)
                    (loss_w / eff_accum).backward()

                    z_val = float(z.detach().item())
                    rc_val = float(rc_tensor.detach().item())
                    loss_scalar = float(loss_w.detach().item())
                    w_l = float((args.dpo_beta * torch.sigmoid(-z.detach())).item())
                    del lp_w, rc_tensor, z, loss_w

                    # Pass 3 (grad): rejected forward + backward, freeing graph immediately
                    lp_l = seq_logprob(model, p_ids, r_ids)
                    ((w_l / eff_accum) * lp_l).backward()
                    del lp_l

                    win_loss += loss_scalar / eff_accum
                    win_rc += rc_val / eff_accum
                    win_rr += float(rr_val.item()) / eff_accum
                    win_acc += (1.0 if z_val > 0.0 else 0.0) / eff_accum

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                running_loss += win_loss
                running_rc += win_rc
                running_rr += win_rr
                running_acc += win_acc
                running_count += 1
                win_s = time.monotonic() - win_t0
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                cur_lr = scheduler.get_last_lr()[0]

                if opt_step % log_every == 0 or opt_step == total_opt_steps:
                    rec = {
                        "step": opt_step,
                        "total_steps": total_opt_steps,
                        "loss": round(win_loss, 6),
                        "rewards_chosen": round(win_rc, 6),
                        "rewards_rejected": round(win_rr, 6),
                        "rewards_margin": round(win_rc - win_rr, 6),
                        "rewards_accuracy": round(win_acc, 4),
                        "grad_norm": round(grad_norm, 6),
                        "lr": cur_lr,
                        "step_s": round(win_s, 2),
                        "peak_mem_gb": round(peak_gb, 3),
                    }
                    step_history.append(rec)
                    print(f"DPO step {opt_step}/{total_opt_steps}: {rec}", flush=True)

                if args.dpo_max_steps <= 0 and args.dpo_eval_steps > 0 and opt_step % args.dpo_eval_steps == 0:
                    mid_eval = run_dpo_eval(val_examples)
                    print(f"DPO mid-eval @ step {opt_step}: {mid_eval}", flush=True)

                if (
                    args.dpo_max_steps <= 0
                    and args.dpo_save_steps > 0
                    and opt_step % args.dpo_save_steps == 0
                    and opt_step < total_opt_steps
                ):
                    ckpt_dir = dpo_out / f"checkpoint-{opt_step}"
                    model.save_pretrained(str(ckpt_dir))
                    tokenizer.save_pretrained(str(ckpt_dir))
                    print(f"Saved DPO checkpoint to {ckpt_dir}", flush=True)

            if opt_step >= total_opt_steps:
                break

        dpo_wall_s = time.monotonic() - dpo_t0
        train_metrics = {
            "train_runtime": round(dpo_wall_s, 2),
            "steps": opt_step,
            "train_loss": round(running_loss / max(1, running_count), 6),
            "train_rewards/chosen": round(running_rc / max(1, running_count), 6),
            "train_rewards/rejected": round(running_rr / max(1, running_count), 6),
            "train_rewards/margins": round((running_rc - running_rr) / max(1, running_count), 6),
            "train_rewards/accuracies": round(running_acc / max(1, running_count), 6),
        }
        eval_metrics = run_dpo_eval(val_examples)
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(
            f"DPO complete in {dpo_wall_s:.1f}s: train={train_metrics} "
            f"eval={eval_metrics} peak_mem_gb={peak_mem_gb:.2f}",
            flush=True,
        )

        (dpo_out / "metrics.json").write_text(
            json.dumps(
                {
                    "stage": args.stage,
                    "sft_adapter": str(args.sft_adapter) if args.sft_adapter else None,
                    "dpo_lora_scope": args.dpo_lora_scope,
                    "dpo_lr": args.dpo_lr,
                    "dpo_beta": args.dpo_beta,
                    "dpo_epochs": args.dpo_epochs,
                    "dpo_max_steps": args.dpo_max_steps,
                    "grad_accum": args.grad_accum,
                    "max_seq_len": args.max_seq_len,
                    "train_rows": len(train_examples),
                    "val_rows": len(val_examples),
                    "scope_params": post_scope,
                    "wall_seconds": round(dpo_wall_s, 2),
                    "peak_mem_gb": round(peak_mem_gb, 3),
                    "train_metrics": train_metrics,
                    "eval_metrics": eval_metrics,
                    "step_history": step_history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        model.save_pretrained(str(dpo_out / "adapter"))
        tokenizer.save_pretrained(str(dpo_out / "adapter"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
