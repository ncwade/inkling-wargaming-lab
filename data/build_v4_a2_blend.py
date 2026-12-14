#!/usr/bin/env python3
"""Build the phase2-v4 combined playthrough corpus and Option-A2 distilled SFT/DPO blend."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HARNESS_REPO = (LAB_ROOT.parent / "Wargaming").resolve()
THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import collect_playthrough_data as cpd  # type: ignore
from train_splits import _prompt_hash, extract_prompt_messages  # type: ignore

_SCENARIO_ID_RE = re.compile(r"([0-9a-f]{8}|seapower-[a-z0-9-]+-[0-9a-f]{8})")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _row_prompt_hash(row: dict[str, Any]) -> str:
    tools = row.get("tools") or None
    if "prompt_messages" in row:
        return _prompt_hash(row["prompt_messages"], tools=tools)
    msgs = row.get("messages") or []
    return _prompt_hash(extract_prompt_messages(msgs), tools=tools)


def _row_session_tokens(row: dict[str, Any]) -> set[str]:
    """Extract session IDs or scenario short-prefixes to enforce strict split hygiene."""
    out: set[str] = set()
    md = row.get("metadata") or {}
    for key in ("session_id",):
        v = str(md.get(key) or "").strip()
        if v:
            out.add(v)
            out.add(v[:8])
    for prov_key in ("chosen_provenance", "rejected_provenance"):
        prov = md.get(prov_key) or {}
        v = str(prov.get("session_id") or "").strip()
        if v:
            out.add(v)
            out.add(v[:8])
    scen = str(row.get("scenario") or "").strip()
    if scen:
        for m in _SCENARIO_ID_RE.findall(scen):
            out.add(m)
            out.add(m[:8])
    return out


def _stratified_sample(
    rows: list[dict[str, Any]],
    cap: int,
    *,
    key_fn,
    seed: int,
) -> list[dict[str, Any]]:
    if cap <= 0 or not rows:
        return []
    if len(rows) <= cap:
        return list(rows)
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        buckets.setdefault(str(key_fn(r)), []).append(r)
    for b in buckets.values():
        rng.shuffle(b)
    selected: list[dict[str, Any]] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < cap:
        progressed = False
        for k in keys:
            if buckets[k]:
                selected.append(buckets[k].pop())
                progressed = True
                if len(selected) >= cap:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _tag_source(row: dict[str, Any], source: str) -> dict[str, Any]:
    out = dict(row)
    md = dict(out.get("metadata") or {})
    md["blend_source"] = source
    out["metadata"] = md
    return out


def build_blend(
    *,
    harness_repo: Path,
    combined_dir: Path,
    pilot_sft_dir: Path,
    pilot_dpo_dir: Path,
    out_dir: Path,
    seed: int = 3417,
    skip_harvest: bool = False,
    pilot_low_train_cap: int = 431,
    pilot_none_train_cap: int = 200,
    pilot_dpo_train_cap: int = 480,
    pilot_dpo_val_cap: int = 70,
) -> dict[str, Any]:
    var_dir = (harness_repo / "var").resolve()
    routing_cfg = (harness_repo / "config" / "specialist-models.tycho-wargaming.json").resolve()
    dataset_tool = (harness_repo / "target" / "debug" / "dataset-tool").resolve()

    if not skip_harvest:
        run_dirs = sorted(
            [p for p in var_dir.glob("a2sft-*-20261211") if p.is_dir()]
            + [p for p in var_dir.glob("inklingsmall-*-20261213") if p.is_dir()]
        )
        cpd.collect_and_write(
            run_dirs,
            scan_var=True,
            var_dir=var_dir,
            out_dir=combined_dir,
            export_prompts=dataset_tool.is_file(),
            dataset_tool=dataset_tool,
            routing_cfg=routing_cfg,
            max_dpo_pairs_per_chosen=3,
            build_train_splits=True,
            val_ratio=0.15,
            split_seed=seed,
            include_child_tasks=True,
            trim_concise_json=dataset_tool.is_file(),
            relabel_zero_thinking=True,
        )

    v4_sft_train = [_tag_source(cpd.relabel_zero_thinking_effort(r), "playthrough_v4") for r in _load_jsonl(combined_dir / "sft_train.jsonl")]
    v4_sft_val = [_tag_source(cpd.relabel_zero_thinking_effort(r), "playthrough_v4") for r in _load_jsonl(combined_dir / "sft_val.jsonl")]
    v4_dpo_train = [_tag_source(cpd.relabel_zero_thinking_effort(r), "playthrough_v4") for r in _load_jsonl(combined_dir / "dpo_train.jsonl")]
    v4_dpo_val = [_tag_source(cpd.relabel_zero_thinking_effort(r), "playthrough_v4") for r in _load_jsonl(combined_dir / "dpo_val.jsonl")]

    v4_split_manifest = json.loads((combined_dir / "split_manifest.json").read_text(encoding="utf-8"))
    v4_train_sids: set[str] = set(v4_split_manifest.get("train_sessions") or [])
    v4_val_sids: set[str] = set(v4_split_manifest.get("val_sessions") or [])
    v4_train_short = v4_train_sids | {s[:8] for s in v4_train_sids}
    v4_val_short = v4_val_sids | {s[:8] for s in v4_val_sids}

    v4_train_phs = {_row_prompt_hash(r) for r in v4_sft_train + v4_dpo_train}
    v4_val_phs = {_row_prompt_hash(r) for r in v4_sft_val + v4_dpo_val}

    # Load and hygiene-filter pilot-sft-ref
    pilot_sft_train_raw = [_tag_source(r, "pilot_ref") for r in _load_jsonl(pilot_sft_dir / "sft_train.jsonl")]
    pilot_sft_val_raw = [_tag_source(r, "pilot_ref") for r in _load_jsonl(pilot_sft_dir / "sft_val.jsonl")]

    def _keep_pilot_train(r: dict[str, Any]) -> bool:
        if _row_prompt_hash(r) in v4_val_phs:
            return False
        if _row_session_tokens(r) & v4_val_short:
            return False
        return True

    def _keep_pilot_val(r: dict[str, Any], train_phs: set[str], train_sids: set[str]) -> bool:
        if _row_prompt_hash(r) in train_phs:
            return False
        if _row_session_tokens(r) & train_sids:
            return False
        return True

    pilot_sft_train_clean = [r for r in pilot_sft_train_raw if _keep_pilot_train(r)]
    pilot_low_train = [
        r for r in pilot_sft_train_clean
        if r.get("reasoning_effort") == "low"
        and bool(str((r.get("messages") or [{}])[-1].get("reasoning_content") or "").strip())
    ]
    pilot_none_train = [
        r for r in pilot_sft_train_clean
        if r.get("reasoning_effort") == "none"
        and not bool(str((r.get("messages") or [{}])[-1].get("reasoning_content") or "").strip())
    ]

    sampled_pilot_low_train = _stratified_sample(
        pilot_low_train, pilot_low_train_cap, key_fn=lambda r: r.get("kind", "unknown"), seed=seed + 1
    )
    sampled_pilot_none_train = _stratified_sample(
        pilot_none_train, pilot_none_train_cap, key_fn=lambda r: r.get("kind", "unknown"), seed=seed + 2
    )

    sft_train = v4_sft_train + sampled_pilot_low_train + sampled_pilot_none_train
    train_sids_all = v4_train_short | {tok for r in sft_train for tok in _row_session_tokens(r)}
    train_phs_all = {_row_prompt_hash(r) for r in sft_train} | {_row_prompt_hash(r) for r in v4_dpo_train}

    pilot_sft_val_clean = [
        r for r in pilot_sft_val_raw if _keep_pilot_val(r, train_phs_all, train_sids_all)
    ]
    pilot_low_val = [
        r for r in pilot_sft_val_clean
        if r.get("reasoning_effort") == "low"
        and bool(str((r.get("messages") or [{}])[-1].get("reasoning_content") or "").strip())
    ]
    pilot_none_val = [
        r for r in pilot_sft_val_clean
        if r.get("reasoning_effort") == "none"
        and not bool(str((r.get("messages") or [{}])[-1].get("reasoning_content") or "").strip())
    ]
    sft_val = v4_sft_val + pilot_low_val + _stratified_sample(
        pilot_none_val, max(25, len(pilot_none_val) // 2), key_fn=lambda r: r.get("kind", "unknown"), seed=seed + 3
    )

    # Blend DPO (playthrough_v4 + pilot-dpo-ref for thought_bloat, verbose_tokens, FoW)
    val_sids_all = v4_val_short | {tok for r in sft_val for tok in _row_session_tokens(r)}
    val_phs_all = {_row_prompt_hash(r) for r in sft_val} | v4_val_phs

    pilot_dpo_train_raw = [_tag_source(r, "pilot_dpo_ref") for r in _load_jsonl(pilot_dpo_dir / "dpo_train.jsonl")]
    pilot_dpo_val_raw = [_tag_source(r, "pilot_dpo_ref") for r in _load_jsonl(pilot_dpo_dir / "dpo_val.jsonl")]

    pilot_dpo_train_clean = [
        r for r in pilot_dpo_train_raw
        if _row_prompt_hash(r) not in val_phs_all and not (_row_session_tokens(r) & val_sids_all)
    ]
    sampled_pilot_dpo_train = _stratified_sample(
        pilot_dpo_train_clean,
        pilot_dpo_train_cap,
        key_fn=lambda r: f"{r.get('reasoning_effort', 'low')}:{str(r.get('reason', '')).split(':')[0]}:{str(r.get('reason', '')).split(':')[1] if ':' in str(r.get('reason', '')) else ''}",
        seed=seed + 4,
    )

    dpo_train = v4_dpo_train + sampled_pilot_dpo_train
    dpo_train_phs = train_phs_all | {_row_prompt_hash(r) for r in dpo_train}
    dpo_train_sids = train_sids_all | {tok for r in dpo_train for tok in _row_session_tokens(r)}

    pilot_dpo_val_clean = [
        r for r in pilot_dpo_val_raw
        if _row_prompt_hash(r) not in dpo_train_phs and not (_row_session_tokens(r) & dpo_train_sids)
    ]
    sampled_pilot_dpo_val = _stratified_sample(
        pilot_dpo_val_clean,
        pilot_dpo_val_cap,
        key_fn=lambda r: f"{r.get('reasoning_effort', 'low')}:{str(r.get('reason', '')).split(':')[0]}",
        seed=seed + 5,
    )
    dpo_val = v4_dpo_val + sampled_pilot_dpo_val

    rng = random.Random(seed)
    rng.shuffle(sft_train)
    rng.shuffle(dpo_train)

    # Hard hygiene verification
    for label, rows in (("sft_train", sft_train), ("sft_val", sft_val), ("dpo_train", dpo_train), ("dpo_val", dpo_val)):
        cpd.assert_zero_leakage(rows, label)
        cpd.assert_zero_secrets(rows, label)

    final_train_phs = {_row_prompt_hash(r) for r in sft_train + dpo_train}
    final_val_phs = {_row_prompt_hash(r) for r in sft_val + dpo_val}
    prompt_overlap = len(final_train_phs & final_val_phs)
    if prompt_overlap:
        raise AssertionError(f"Prompt overlap detected between blended train and val: {prompt_overlap}")

    # Strict session-ID overlap check on session-tagged rows
    final_train_sids = {
        str((r.get("metadata") or {}).get("session_id") or "")
        for r in sft_train
        if (r.get("metadata") or {}).get("session_id")
    } | {
        str(((r.get("metadata") or {}).get("chosen_provenance") or {}).get("session_id") or "")
        for r in dpo_train
        if ((r.get("metadata") or {}).get("chosen_provenance") or {}).get("session_id")
    }
    final_val_sids = {
        str((r.get("metadata") or {}).get("session_id") or "")
        for r in sft_val
        if (r.get("metadata") or {}).get("session_id")
    } | {
        str(((r.get("metadata") or {}).get("chosen_provenance") or {}).get("session_id") or "")
        for r in dpo_val
        if ((r.get("metadata") or {}).get("chosen_provenance") or {}).get("session_id")
    }
    session_overlap = len(final_train_sids & final_val_sids)
    if session_overlap:
        raise AssertionError(f"Session overlap detected between blended train and val: {session_overlap}")

    # Option-A2 reasoning parity check
    all_sft = sft_train + sft_val
    low_rows = [r for r in all_sft if r.get("reasoning_effort") == "low"]
    none_rows = [r for r in all_sft if r.get("reasoning_effort") == "none"]
    low_with_rc = sum(1 for r in low_rows if bool(str((r.get("messages") or [{}])[-1].get("reasoning_content") or "").strip()))
    none_without_rc = sum(1 for r in none_rows if not bool(str((r.get("messages") or [{}])[-1].get("reasoning_content") or "").strip()))
    low_pct = round(100.0 * low_with_rc / len(low_rows), 2) if low_rows else 100.0
    none_pct = round(100.0 * none_without_rc / len(none_rows), 2) if none_rows else 100.0
    if low_pct != 100.0 or none_pct != 100.0:
        raise AssertionError(f"Option-A2 invariant failed: low_pct={low_pct}, none_pct={none_pct}")

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "sft_train.jsonl", sft_train)
    _write_jsonl(out_dir / "sft_val.jsonl", sft_val)
    _write_jsonl(out_dir / "dpo_train.jsonl", dpo_train)
    _write_jsonl(out_dir / "dpo_val.jsonl", dpo_val)

    def _sft_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "by_source": dict(sorted(Counter((r.get("metadata") or {}).get("blend_source", "unknown") for r in rows).items())),
            "by_reasoning_effort": dict(sorted(Counter(r.get("reasoning_effort", "unknown") for r in rows).items())),
            "by_source_effort": dict(sorted(Counter(f"{(r.get('metadata') or {}).get('blend_source', 'unknown')}:{r.get('reasoning_effort', 'unknown')}" for r in rows).items())),
            "by_kind": dict(sorted(Counter(r.get("kind", "unknown") for r in rows).items())),
            "child_task_rows": sum(1 for r in rows if (r.get("metadata") or {}).get("is_child_task")),
            "validate_completion_passed": sum(1 for r in rows if (r.get("metadata") or {}).get("validate_completion_passed") is True),
        }

    def _dpo_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "by_source": dict(sorted(Counter((r.get("metadata") or {}).get("blend_source", "unknown") for r in rows).items())),
            "by_reasoning_effort": dict(sorted(Counter(r.get("reasoning_effort", "unknown") for r in rows).items())),
            "by_reason": dict(sorted(Counter(str(r.get("reason", "unknown")) for r in rows).items())),
        }

    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "combined_corpus_dir": str(combined_dir),
        "sft_train": _sft_summary(sft_train),
        "sft_val": _sft_summary(sft_val),
        "dpo_train": _dpo_summary(dpo_train),
        "dpo_val": _dpo_summary(dpo_val),
        "hygiene": {
            "heldout_leaks": 0,
            "secret_pattern_matches": 0,
            "train_val_session_overlap": session_overlap,
            "train_val_prompt_overlap": prompt_overlap,
            "low_rows_with_thinking_pct": low_pct,
            "none_rows_without_thinking_pct": none_pct,
            "causal_destruction_claim_dpo_train": sum(1 for r in dpo_train if "causal_destruction_claim" in str(r.get("reason", ""))),
            "conciseness_dpo_train": sum(1 for r in dpo_train if "thought_bloat" in str(r.get("reason", "")) or "verbose_tokens" in str(r.get("reason", ""))),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build phase2-v4 combined corpus and Option-A2 distilled blend.")
    parser.add_argument("--harness-repo", type=Path, default=DEFAULT_HARNESS_REPO)
    parser.add_argument("--combined-dir", type=Path, default=LAB_ROOT / "var" / "phase2-v4-combined-20261213")
    parser.add_argument("--pilot-sft-dir", type=Path, default=LAB_ROOT / "var" / "pilot-sft-ref")
    parser.add_argument("--pilot-dpo-dir", type=Path, default=LAB_ROOT / "var" / "pilot-dpo-ref")
    parser.add_argument("--out-dir", type=Path, default=LAB_ROOT / "var" / "phase2-v4-a2-blend-20261213")
    parser.add_argument("--seed", type=int, default=3417)
    parser.add_argument("--skip-harvest", action="store_true")
    parser.add_argument("--pilot-low-train-cap", type=int, default=431)
    parser.add_argument("--pilot-none-train-cap", type=int, default=200)
    parser.add_argument("--pilot-dpo-train-cap", type=int, default=480)
    parser.add_argument("--pilot-dpo-val-cap", type=int, default=70)
    args = parser.parse_args()

    manifest = build_blend(
        harness_repo=args.harness_repo.resolve(),
        combined_dir=args.combined_dir.resolve(),
        pilot_sft_dir=args.pilot_sft_dir.resolve(),
        pilot_dpo_dir=args.pilot_dpo_dir.resolve(),
        out_dir=args.out_dir.resolve(),
        seed=args.seed,
        skip_harvest=args.skip_harvest,
        pilot_low_train_cap=args.pilot_low_train_cap,
        pilot_none_train_cap=args.pilot_none_train_cap,
        pilot_dpo_train_cap=args.pilot_dpo_train_cap,
        pilot_dpo_val_cap=args.pilot_dpo_val_cap,
    )
    print(json.dumps({
        "sft_train": manifest["sft_train"]["count"],
        "sft_val": manifest["sft_val"]["count"],
        "dpo_train": manifest["dpo_train"]["count"],
        "dpo_val": manifest["dpo_val"]["count"],
        "hygiene": manifest["hygiene"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
