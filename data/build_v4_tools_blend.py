#!/usr/bin/env python3
"""Merge phase2-v4-a2-blend with synthetic/live Battle Context Tool trajectories."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

LAB_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = str(Path(__file__).resolve().parent)
if DATA_DIR not in sys.path:
    sys.path.insert(0, DATA_DIR)

from collect_playthrough_data import FORBIDDEN_HELDOUT_SESSIONS, scrub_text as scrub_secrets  # type: ignore
from generate_battle_context_sft import (  # type: ignore
    ENTITY_TOKEN_RE,
    SECRET_LEAK_RE,
    load_eval_exclusion_sets,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(scrub_secrets(json.dumps(r, ensure_ascii=False)) + "\n")


def _row_prompt_hash(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    payload = {"messages": messages, "tools": tools or []}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def _extract_session_id(row: dict[str, Any]) -> str:
    meta = row.get("metadata") or {}
    sid = str(meta.get("session_id") or "")
    if sid:
        return sid
    cp = meta.get("chosen_provenance") or {}
    return str(cp.get("session_id") or "")


def merge_and_verify_blend(
    *,
    base_dir: Path,
    extra_dirs: list[Path],
    out_dir: Path,
    seed: int = 3418,
) -> dict[str, Any]:
    sft_train = _load_jsonl(base_dir / "sft_train.jsonl")
    sft_val = _load_jsonl(base_dir / "sft_val.jsonl")
    dpo_train = _load_jsonl(base_dir / "dpo_train.jsonl")
    dpo_val = _load_jsonl(base_dir / "dpo_val.jsonl")

    for ed in extra_dirs:
        if (ed / "sft_train.jsonl").is_file():
            sft_train.extend(_load_jsonl(ed / "sft_train.jsonl"))
        if (ed / "sft_val.jsonl").is_file():
            sft_val.extend(_load_jsonl(ed / "sft_val.jsonl"))
        if (ed / "dpo_train.jsonl").is_file():
            dpo_train.extend(_load_jsonl(ed / "dpo_train.jsonl"))
        if (ed / "dpo_val.jsonl").is_file():
            dpo_val.extend(_load_jsonl(ed / "dpo_val.jsonl"))

    rng = random.Random(seed)
    rng.shuffle(sft_train)
    rng.shuffle(dpo_train)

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
            "with_tools": sum(1 for r in rows if r.get("tools")),
            "with_tool_call_comp": sum(1 for r in rows if (r.get("chosen") or {}).get("tool_calls") or (r.get("rejected") or {}).get("tool_calls")),
        }

    manifest = {
        "schema_version": "1.0",
        "seed": seed,
        "base_dir": str(base_dir),
        "extra_dirs": [str(d) for d in extra_dirs],
        "sft_train": summarize_sft(sft_train),
        "sft_val": summarize_sft(sft_val),
        "dpo_train": summarize_dpo(dpo_train),
        "dpo_val": summarize_dpo(dpo_val),
        "hygiene": hygiene,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge phase2-v4-a2-blend with Battle Context Tool dataset.")
    parser.add_argument("--base-dir", type=Path, default=LAB_ROOT / "var" / "phase2-v4-a2-blend-20261213")
    parser.add_argument("--extra-dir", type=Path, action="append", dest="extra_dirs", default=[])
    parser.add_argument("--out-dir", type=Path, default=LAB_ROOT / "var" / "phase2-v4-tools-blend-20261215")
    parser.add_argument("--seed", type=int, default=3418)
    args = parser.parse_args()

    extra_dirs = args.extra_dirs or [LAB_ROOT / "var" / "synthetic-battle-context-20261215"]
    manifest = merge_and_verify_blend(
        base_dir=args.base_dir,
        extra_dirs=extra_dirs,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
