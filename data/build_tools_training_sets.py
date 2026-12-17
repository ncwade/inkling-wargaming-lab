#!/usr/bin/env python3
"""Build Run 1 (warm-start) and Run 2 (full SFT + stratified DPO) Battle Context training sets."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
from typing import Any, Callable

LAB_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = str(Path(__file__).resolve().parent)
if DATA_DIR not in sys.path:
    sys.path.insert(0, DATA_DIR)

from build_v4_tools_blend import (  # type: ignore
    _extract_session_id,
    _load_jsonl,
    _row_prompt_hash,
    _write_jsonl,
)
from collect_playthrough_data import FORBIDDEN_HELDOUT_SESSIONS  # type: ignore
from generate_battle_context_sft import (  # type: ignore
    ENTITY_TOKEN_RE,
    SECRET_LEAK_RE,
    load_eval_exclusion_sets,
)


def _reason_bucket(row: dict[str, Any]) -> str:
    reason = str(row.get("reason") or "unknown")
    if reason.startswith("stage2:verbose_tokens:"):
        return "stage2:verbose_tokens"
    return reason


def stratified_sample(
    rows: list[dict[str, Any]],
    target_n: int,
    key_fn: Callable[[dict[str, Any]], tuple[Any, ...]],
    seed: int,
) -> list[dict[str, Any]]:
    """Sample target_n rows balancing across strata by capping dominant strata evenly."""
    if target_n <= 0 or not rows:
        return []
    if target_n >= len(rows):
        out = list(rows)
        random.Random(seed).shuffle(out)
        return out

    rng = random.Random(seed)
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[key_fn(r)].append(r)

    ordered_keys = sorted(buckets.keys(), key=lambda k: (len(buckets[k]), str(k)))
    for k in ordered_keys:
        rng.shuffle(buckets[k])

    alloc: dict[tuple[Any, ...], int] = {k: 0 for k in ordered_keys}
    remaining = target_n
    active = list(ordered_keys)

    # Water-filling allocation: preserve rare strata completely before capping dominant strata.
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active: list[tuple[Any, ...]] = []
        progressed = False
        for k in active:
            if remaining <= 0:
                break
            cap_left = len(buckets[k]) - alloc[k]
            if cap_left <= 0:
                continue
            take = min(cap_left, share, remaining)
            alloc[k] += take
            remaining -= take
            progressed = True
            if alloc[k] < len(buckets[k]):
                next_active.append(k)
        if not progressed:
            break
        active = next_active

    sampled: list[dict[str, Any]] = []
    for k in ordered_keys:
        sampled.extend(buckets[k][: alloc[k]])
    rng.shuffle(sampled)
    return sampled


def verify_split_hygiene(
    *,
    sft_train: list[dict[str, Any]],
    sft_val: list[dict[str, Any]],
    dpo_train: list[dict[str, Any]],
    dpo_val: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify zero eval/heldout leakage, clean train/val split, dict tool args, and effort parity."""
    eval_case_ids, eval_entities = load_eval_exclusion_sets()
    heldout_leaks = 0
    eval_case_id_overlaps = 0
    eval_entity_overlaps = 0
    secret_matches = 0
    dict_arg_violations = 0
    low_total = low_with_think = none_total = none_without_think = 0

    for split_rows, is_dpo in (
        (sft_train, False),
        (sft_val, False),
        (dpo_train, True),
        (dpo_val, True),
    ):
        for r in split_rows:
            meta = r.get("metadata") or {}
            sid = _extract_session_id(r)
            if sid and sid in FORBIDDEN_HELDOUT_SESSIONS:
                heldout_leaks += 1
            if str(meta.get("case_id") or "") in eval_case_ids:
                eval_case_id_overlaps += 1
            if SECRET_LEAK_RE.search(json.dumps(r, ensure_ascii=False)):
                secret_matches += 1

            eff = str(r.get("reasoning_effort") or "none")
            msgs = r["prompt_messages"] if is_dpo else r["messages"]
            if not is_dpo:
                ass_msgs = [m for m in msgs if m.get("role") == "assistant"]
                has_think = any(bool(m.get("reasoning_content")) for m in ass_msgs)
                if eff == "low":
                    low_total += 1
                    if has_think:
                        low_with_think += 1
                elif eff == "none":
                    none_total += 1
                    if not has_think:
                        none_without_think += 1

            for m in msgs:
                for tc in m.get("tool_calls", []) or []:
                    if not isinstance(tc.get("function", {}).get("arguments"), dict):
                        dict_arg_violations += 1

            if is_dpo:
                for ck in ("chosen", "rejected"):
                    for tc in r[ck].get("tool_calls", []) or []:
                        if not isinstance(tc.get("function", {}).get("arguments"), dict):
                            dict_arg_violations += 1

            if meta.get("blend_source") == "synthetic_bct":
                for tok in ENTITY_TOKEN_RE.findall(json.dumps(r, ensure_ascii=False)):
                    if tok in eval_entities:
                        eval_entity_overlaps += 1

    train_sids = {_extract_session_id(r) for r in sft_train + dpo_train if _extract_session_id(r)}
    val_sids = {_extract_session_id(r) for r in sft_val + dpo_val if _extract_session_id(r)}
    train_phashes = {_row_prompt_hash(r["messages"][:-1], r.get("tools")) for r in sft_train}
    val_phashes = {_row_prompt_hash(r["messages"][:-1], r.get("tools")) for r in sft_val}
    dpo_train_ph = {_row_prompt_hash(r["prompt_messages"], r.get("tools")) for r in dpo_train}
    dpo_val_ph = {_row_prompt_hash(r["prompt_messages"], r.get("tools")) for r in dpo_val}

    hygiene = {
        "heldout_leaks": heldout_leaks,
        "eval_entity_overlaps": eval_entity_overlaps,
        "eval_case_id_overlaps": eval_case_id_overlaps,
        "secret_pattern_matches": secret_matches,
        "train_val_session_overlap": len(train_sids & val_sids),
        "train_val_prompt_overlap": len(train_phashes & val_phashes) + len(dpo_train_ph & dpo_val_ph),
        "all_tool_args_are_dicts": dict_arg_violations == 0,
        "dict_arg_violations": dict_arg_violations,
        "low_rows_with_thinking_pct": round(100.0 * low_with_think / max(1, low_total), 2) if low_total else 100.0,
        "none_rows_without_thinking_pct": round(100.0 * none_without_think / max(1, none_total), 2) if none_total else 100.0,
    }
    assert hygiene["heldout_leaks"] == 0, hygiene
    assert hygiene["eval_entity_overlaps"] == 0, hygiene
    assert hygiene["eval_case_id_overlaps"] == 0, hygiene
    assert hygiene["secret_pattern_matches"] == 0, hygiene
    assert hygiene["train_val_session_overlap"] == 0, hygiene
    assert hygiene["train_val_prompt_overlap"] == 0, hygiene
    assert hygiene["all_tool_args_are_dicts"], hygiene
    assert hygiene["low_rows_with_thinking_pct"] == 100.0, hygiene
    assert hygiene["none_rows_without_thinking_pct"] == 100.0, hygiene
    return hygiene


def _write_dataset(
    *,
    name: str,
    out_dir: Path,
    base_dir: Path,
    extra_dir: Path,
    sft_train: list[dict[str, Any]],
    sft_val: list[dict[str, Any]],
    dpo_train: list[dict[str, Any]],
    dpo_val: list[dict[str, Any]],
    notes: dict[str, Any],
) -> dict[str, Any]:
    hygiene = verify_split_hygiene(
        sft_train=sft_train,
        sft_val=sft_val,
        dpo_train=dpo_train,
        dpo_val=dpo_val,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "sft_train.jsonl", sft_train)
    _write_jsonl(out_dir / "sft_val.jsonl", sft_val)
    _write_jsonl(out_dir / "dpo_train.jsonl", dpo_train)
    _write_jsonl(out_dir / "dpo_val.jsonl", dpo_val)

    def summarize_sft(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "by_source": dict(Counter((r.get("metadata") or {}).get("blend_source", "unknown") for r in rows)),
            "by_reasoning_effort": dict(Counter(r.get("reasoning_effort", "none") for r in rows)),
            "with_tools": sum(1 for r in rows if r.get("tools")),
            "with_tool_role_turn": sum(1 for r in rows if any(m.get("role") == "tool" for m in r.get("messages", []))),
        }

    def summarize_dpo(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "by_source": dict(Counter((r.get("metadata") or {}).get("blend_source", "playthrough_v4") for r in rows)),
            "by_reasoning_effort": dict(Counter(r.get("reasoning_effort", "none") for r in rows)),
            "by_reason": dict(Counter(_reason_bucket(r) for r in rows)),
            "with_tools": sum(1 for r in rows if r.get("tools")),
            "with_tool_call_comp": sum(
                1
                for r in rows
                if (r.get("chosen") or {}).get("tool_calls") or (r.get("rejected") or {}).get("tool_calls")
            ),
        }

    manifest = {
        "schema_version": "1.0",
        "name": name,
        "base_dir": str(base_dir),
        "extra_dir": str(extra_dir),
        "notes": notes,
        "sft_train": summarize_sft(sft_train),
        "sft_val": summarize_sft(sft_val),
        "dpo_train": summarize_dpo(dpo_train),
        "dpo_val": summarize_dpo(dpo_val),
        "hygiene": hygiene,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_training_sets(
    *,
    base_dir: Path,
    extra_dir: Path,
    warmstart_out: Path,
    full_out: Path,
    warm_sft_replay_train: int = 143,
    warm_sft_replay_val: int = 25,
    warm_dpo_replay_train: int = 97,
    warm_dpo_replay_val: int = 35,
    full_dpo_replay_train: int = 257,
    full_dpo_replay_val: int = 55,
) -> dict[str, dict[str, Any]]:
    """Build Run 1 warm-start and Run 2 full + stratified DPO training sets."""
    base_sft_train = _load_jsonl(base_dir / "sft_train.jsonl")
    base_sft_val = _load_jsonl(base_dir / "sft_val.jsonl")
    base_dpo_train = _load_jsonl(base_dir / "dpo_train.jsonl")
    base_dpo_val = _load_jsonl(base_dir / "dpo_val.jsonl")

    bct_sft_train = _load_jsonl(extra_dir / "sft_train.jsonl")
    bct_sft_val = _load_jsonl(extra_dir / "sft_val.jsonl")
    bct_dpo_train = _load_jsonl(extra_dir / "dpo_train.jsonl")
    bct_dpo_val = _load_jsonl(extra_dir / "dpo_val.jsonl")

    sft_stratum = lambda r: (
        str((r.get("metadata") or {}).get("blend_source", "unknown")),
        str(r.get("reasoning_effort", "none")),
    )
    dpo_stratum = lambda r: (
        _reason_bucket(r),
        str(r.get("reasoning_effort", "none")),
    )

    # Run 1: Warm-start SFT + Attention-Only DPO
    w_sft_train = list(bct_sft_train) + stratified_sample(base_sft_train, warm_sft_replay_train, sft_stratum, seed=3420)
    random.Random(3420).shuffle(w_sft_train)
    w_sft_val = list(bct_sft_val) + stratified_sample(base_sft_val, warm_sft_replay_val, sft_stratum, seed=3420 + 1)

    w_dpo_train = list(bct_dpo_train) + stratified_sample(base_dpo_train, warm_dpo_replay_train, dpo_stratum, seed=3421)
    random.Random(3421).shuffle(w_dpo_train)
    w_dpo_val = list(bct_dpo_val) + stratified_sample(base_dpo_val, warm_dpo_replay_val, dpo_stratum, seed=3421 + 1)

    warm_manifest = _write_dataset(
        name="phase2-v4-bct-warmstart-20261215",
        out_dir=warmstart_out,
        base_dir=base_dir,
        extra_dir=extra_dir,
        sft_train=w_sft_train,
        sft_val=w_sft_val,
        dpo_train=w_dpo_train,
        dpo_val=w_dpo_val,
        notes={
            "sft_replay_seed": 3420,
            "dpo_replay_seed": 3421,
        },
    )

    # Run 2: Full V4+Tools SFT + Stratified Attention-Only DPO (400/80 budget)
    f_sft_train = list(base_sft_train) + list(bct_sft_train)
    random.Random(3418).shuffle(f_sft_train)
    f_sft_val = list(base_sft_val) + list(bct_sft_val)

    f_dpo_train = list(bct_dpo_train) + stratified_sample(base_dpo_train, full_dpo_replay_train, dpo_stratum, seed=3422)
    random.Random(3422).shuffle(f_dpo_train)
    f_dpo_val = list(bct_dpo_val) + stratified_sample(base_dpo_val, full_dpo_replay_val, dpo_stratum, seed=3422 + 1)

    full_manifest = _write_dataset(
        name="phase2-v4-tools-full-20261215",
        out_dir=full_out,
        base_dir=base_dir,
        extra_dir=extra_dir,
        sft_train=f_sft_train,
        sft_val=f_sft_val,
        dpo_train=f_dpo_train,
        dpo_val=f_dpo_val,
        notes={
            "sft_seed": 3418,
            "dpo_replay_seed": 3422,
        },
    )

    return {
        "warmstart": warm_manifest,
        "full": full_manifest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Run 1 warm-start and Run 2 full Battle Context datasets.")
    parser.add_argument("--base-dir", type=Path, default=LAB_ROOT / "var" / "phase2-v4-a2-blend-20261213")
    parser.add_argument("--extra-dir", type=Path, default=LAB_ROOT / "var" / "synthetic-battle-context-20261215")
    parser.add_argument("--warmstart-out", type=Path, default=LAB_ROOT / "var" / "phase2-v4-bct-warmstart-20261215")
    parser.add_argument("--full-out", type=Path, default=LAB_ROOT / "var" / "phase2-v4-tools-full-20261215")
    args = parser.parse_args()

    res = build_training_sets(
        base_dir=args.base_dir,
        extra_dir=args.extra_dir,
        warmstart_out=args.warmstart_out,
        full_out=args.full_out,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
