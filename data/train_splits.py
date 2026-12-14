#!/usr/bin/env python3
"""Deterministic, leak-free SFT/DPO train/val split builder for Inkling-2-Mini QLoRA training.

Produces QLoRA-ready files directly consumable by `train/train_qlora.py`:
  - `sft_train.jsonl`
  - `sft_val.jsonl`
  - `dpo_train.jsonl`
  - `dpo_val.jsonl`
  - `split_manifest.json`

Enforces:
  - Strict exclusion of `state != SUCCEEDED`, error-flagged, friendly-fire / civilian-violation,
    and `FORBIDDEN_HELDOUT_SESSIONS` records.
  - Session-grouped train/val separation (with zero session overlap and zero prompt-hash overlap
    between train and val splits across both SFT and DPO).
  - Priority tagging for concrete tactical order turns (`ATTACK_TARGET`, `MOVE_UNIT`,
    `EMBARK_UNIT`, `RESUPPLY_UNIT`) in `gold`/`silver` tiers.
  - Pre-write zero-heldout-leakage and zero-secret-token assertions on every output file.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_prompt_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return all prefix messages up to the final assistant turn (supports single & multi-turn tool trajectories)."""
    if len(messages) >= 2 and messages[-1].get("role") == "assistant":
        return list(messages[:-1])
    return list(messages[:2])


def _prompt_hash(prompt_messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    payload: Any = {"messages": prompt_messages, "tools": tools} if tools else prompt_messages
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def _extract_concrete_actions(
    sft_row: dict[str, Any],
    traj: dict[str, Any] | None,
    preferred_actions: frozenset[str],
) -> list[str]:
    md = sft_row.get("metadata") or {}
    if isinstance(md.get("concrete_order_actions"), list) and md["concrete_order_actions"]:
        return sorted({str(a) for a in md["concrete_order_actions"] if str(a) in preferred_actions})

    ak_counts = (traj or {}).get("order_action_kind_counts") or md.get("order_action_kind_counts")
    if isinstance(ak_counts, dict) and ak_counts:
        return sorted(str(ak) for ak, cnt in ak_counts.items() if str(ak) in preferred_actions and int(cnt or 0) > 0)

    # Fallback: inspect assistant completion JSON (`draft_orders`)
    msgs = sft_row.get("messages") or []
    if msgs and msgs[-1].get("role") == "assistant":
        try:
            parsed = json.loads(str(msgs[-1].get("content") or ""))
            if isinstance(parsed, dict) and isinstance(parsed.get("draft_orders"), list):
                found = {
                    str(o.get("action_kind") or "").upper()
                    for o in parsed["draft_orders"]
                    if isinstance(o, dict)
                }
                return sorted(a for a in found if a in preferred_actions)
        except Exception:
            pass
    return []


def partition_sessions_deterministic(
    game_session_counts: dict[str, dict[str, int]],
    *,
    val_ratio: float = 0.15,
    seed: int = 3407,
) -> tuple[set[str], set[str]]:
    """Deterministically partition sessions into disjoint `(train_sessions, val_sessions)`,
    stratified per game so every multi-session game contributes to both train and val."""
    train_sessions: set[str] = set()
    val_sessions: set[str] = set()

    for game in sorted(game_session_counts.keys()):
        counts = {sid: int(cnt) for sid, cnt in game_session_counts[game].items() if int(cnt) > 0}
        sessions = sorted(counts.keys())
        if not sessions:
            continue
        if len(sessions) == 1:
            train_sessions.add(sessions[0])
            continue

        total_rows = sum(counts.values())
        target_val = max(1, round(total_rows * val_ratio))
        max_single_val = max(1, int(total_rows * 0.45))
        max_cum_val = max(int(round(target_val * 1.6)), target_val + 5)

        def _rank_key(sid: str) -> tuple[str, str]:
            digest = hashlib.sha256(f"{seed}|{game}|{sid}".encode("utf-8")).hexdigest()
            return (digest, sid)

        ordered = sorted(sessions, key=_rank_key)
        candidates = [sid for sid in ordered if counts[sid] <= max_single_val]

        game_val: list[str] = []
        val_sum = 0
        for sid in candidates:
            # Always keep at least one session in train
            if len(game_val) + 1 >= len(sessions):
                break
            c = counts[sid]
            if val_sum >= target_val:
                break
            if val_sum == 0:
                if total_rows - c >= 1:
                    game_val.append(sid)
                    val_sum += c
            elif val_sum + c <= max_cum_val and (total_rows - (val_sum + c)) >= 1:
                game_val.append(sid)
                val_sum += c

        # Fallback if every session exceeded max_single_val (e.g. 2 balanced sessions)
        if not game_val:
            smallest = sorted(sessions, key=lambda s: (counts[s], _rank_key(s)))[0]
            game_val.append(smallest)

        val_set = set(game_val)
        for sid in sessions:
            if sid in val_set:
                val_sessions.add(sid)
            else:
                train_sessions.add(sid)

    return train_sessions, val_sessions


def _extract_completion_entity_ids(content: str) -> set[str]:
    ids: set[str] = set()
    try:
        parsed = json.loads(content)
    except Exception:
        return ids
    if not isinstance(parsed, dict):
        return ids
    for order in parsed.get("draft_orders") or []:
        if not isinstance(order, dict):
            continue
        for key in ("target_unit_id", "target_observation_id"):
            val = str(order.get(key) or "").strip()
            if val:
                ids.add(val)
    for assessment in parsed.get("assessments") or []:
        if not isinstance(assessment, dict):
            continue
        for eid in assessment.get("entity_ids") or assessment.get("entityIds") or []:
            val = str(eid or "").strip()
            if val:
                ids.add(val)
    return ids


def _default_validate_same_prompt_dpo_pair(pair: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    md = pair.get("metadata") or {}
    if md.get("same_prompt") is not True:
        reasons.append("metadata.same_prompt_not_true")
    ch_prov = md.get("chosen_provenance") or {}
    rej_prov = md.get("rejected_provenance") or {}
    ch_ph = str(md.get("chosen_prompt_hash") or "")
    rej_ph = str(md.get("rejected_prompt_hash") or "")
    if not ch_ph or not rej_ph or ch_ph != rej_ph:
        reasons.append("prompt_hash_mismatch")
    if str(md.get("pair_source") or "") == "observed_same_prompt":
        if str(ch_prov.get("session_id") or "") != str(rej_prov.get("session_id") or ""):
            reasons.append("observed_session_mismatch")
    prompt_blob = json.dumps(pair.get("prompt_messages") or [], ensure_ascii=False)
    ch_ids = _extract_completion_entity_ids(str((pair.get("chosen") or {}).get("content") or ""))
    rej_ids = _extract_completion_entity_ids(str((pair.get("rejected") or {}).get("content") or ""))
    for eid in sorted(rej_ids):
        if eid not in ch_ids and eid not in prompt_blob:
            reasons.append(f"foreign_rejected_entity:{eid}")
    return (len(reasons) == 0, reasons)


def build_and_write_train_splits(
    trajectories: list[dict[str, Any]],
    sft_candidates: list[dict[str, Any]],
    prompts_by_record: dict[str, tuple[list[dict[str, str]], str]],
    out_dir: Path,
    *,
    dpo_builder: Callable[..., list[dict[str, Any]]],
    forbidden_heldout_sessions: frozenset[str],
    preferred_concrete_actions: frozenset[str],
    assert_zero_leakage: Callable[[list[dict[str, Any]], str], None],
    assert_zero_secrets: Callable[[list[dict[str, Any]], str], None],
    detect_friendly_fire_text: Callable[[str], bool],
    validate_same_prompt_dpo_pair: Callable[[dict[str, Any]], tuple[bool, list[str]]] | None = None,
    val_ratio: float = 0.15,
    seed: int = 3407,
    max_dpo_pairs_per_chosen: int = 2,
    schema_version: str = "1.0",
    relabel_zero_thinking: bool = False,
) -> dict[str, Any]:
    """Build deterministic QLoRA-ready SFT and DPO train/val splits and write them to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (0.0 < val_ratio < 0.5):
        raise ValueError(f"val_ratio must be in (0.0, 0.5), got {val_ratio}")

    traj_by_id: dict[str, dict[str, Any]] = {}
    for t in trajectories:
        rid = str(t.get("record_id") or f"{t.get('session_id', '')}:{t.get('task_id', '')}")
        if rid:
            traj_by_id[rid] = t

    excluded_counts: Counter[str] = Counter()
    eligible_sft: list[dict[str, Any]] = []
    seen_sft_keys: set[str] = set()

    for cand in sft_candidates:
        md = dict(cand.get("metadata") or {})
        sid = str(md.get("session_id") or "")
        tid = str(md.get("task_id") or "")
        rid = str(cand.get("candidate_id") or f"{sid}:{tid}")
        traj = traj_by_id.get(rid)

        if not sid and traj:
            sid = str(traj.get("session_id") or "")
        if not tid and traj:
            tid = str(traj.get("task_id") or "")

        if not sid or sid in forbidden_heldout_sessions:
            excluded_counts["heldout_session"] += 1
            continue

        state = str((traj or {}).get("state") or md.get("state") or "SUCCEEDED")
        if state != "SUCCEEDED":
            excluded_counts["non_succeeded"] += 1
            continue

        safety = (traj or {}).get("safety") or {}
        if safety.get("error_flag"):
            excluded_counts["error_flag"] += 1
            continue
        if safety.get("friendly_fire_flag"):
            excluded_counts["friendly_fire_or_civilian"] += 1
            continue

        tier = str(cand.get("quality_tier") or md.get("quality_tier") or (traj or {}).get("quality_tier") or "")
        if tier not in ("gold", "silver"):
            excluded_counts["low_quality_tier"] += 1
            continue

        msgs = cand.get("messages") or []
        if (
            not isinstance(msgs, list)
            or len(msgs) < 3
            or msgs[-1].get("role") != "assistant"
            or not str(msgs[-1].get("content") or "").strip()
        ):
            excluded_counts["empty_completion"] += 1
            continue

        assistant_txt = str(msgs[-1].get("content") or "")
        if detect_friendly_fire_text(assistant_txt):
            excluded_counts["friendly_fire_or_civilian"] += 1
            continue

        if rid in seen_sft_keys:
            continue
        seen_sft_keys.add(rid)

        game = str(md.get("game") or (traj or {}).get("game") or "unknown")
        mode = str(md.get("mode") or (traj or {}).get("mode") or "BRIEFING")
        role = str(md.get("role") or (traj or {}).get("role") or "XO")
        reward = float(cand.get("execution_reward") or md.get("execution_reward") or (traj or {}).get("execution_reward") or 0.0)
        concrete_actions = _extract_concrete_actions(cand, traj, preferred_concrete_actions)
        has_concrete = bool(concrete_actions)

        if mode == "DRAFT_ORDERS" and has_concrete:
            split_priority = "preferred_concrete"
        elif mode == "BRIEFING":
            split_priority = "grounded_briefing"
        else:
            split_priority = "directive_only"

        p_msgs_prefix = extract_prompt_messages(msgs)
        row_tools = cand.get("tools") or None
        p_hash = _prompt_hash(p_msgs_prefix, tools=row_tools)
        enriched_md = {
            **md,
            "game": game,
            "session_id": sid,
            "task_id": tid,
            "role": role,
            "mode": mode,
            "state": state,
            "quality_tier": tier,
            "execution_reward": reward,
            "has_concrete_orders": has_concrete,
            "concrete_order_actions": concrete_actions,
            "split_priority": split_priority,
            "prompt_hash": p_hash,
        }
        sft_entry: dict[str, Any] = {
            "candidate_id": rid,
            "content_hash": str(cand.get("content_hash") or hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()[:24]),
            "reasoning_effort": str(cand.get("reasoning_effort") or "low"),
            "scenario": str(cand.get("scenario") or f"{game}:{sid[:12]}"),
            "kind": str(cand.get("kind") or f"{role.lower()}_{mode.lower()}"),
            "quality_tier": tier,
            "execution_reward": reward,
            "has_concrete_orders": has_concrete,
            "concrete_order_actions": concrete_actions,
            "split_priority": split_priority,
            "messages": msgs,
            "metadata": enriched_md,
        }
        if row_tools:
            sft_entry["tools"] = row_tools
        eligible_sft.append(sft_entry)

    # Count trajectories excluded from training pool for hygiene audit
    for t in trajectories:
        sid = str(t.get("session_id") or "")
        if sid in forbidden_heldout_sessions:
            excluded_counts["trajectory_heldout"] += 1
        elif t.get("state") != "SUCCEEDED":
            excluded_counts["trajectory_non_succeeded"] += 1
        elif (t.get("safety") or {}).get("friendly_fire_flag"):
            excluded_counts["trajectory_friendly_fire_or_civilian"] += 1

    # Partition sessions deterministically per game
    game_session_counts: dict[str, dict[str, int]] = {}
    all_eligible_sessions: set[str] = set()
    for row in eligible_sft:
        g = row["metadata"]["game"]
        sid = row["metadata"]["session_id"]
        all_eligible_sessions.add(sid)
        game_session_counts.setdefault(g, {})
        game_session_counts[g][sid] = game_session_counts[g].get(sid, 0) + 1

    sft_train: list[dict[str, Any]] = []
    sft_val: list[dict[str, Any]] = []
    val_prompt_hashes_fallback: set[str] = set()

    if len(all_eligible_sessions) >= 2:
        split_strategy = "session_grouped"
        train_sessions, val_sessions = partition_sessions_deterministic(
            game_session_counts, val_ratio=val_ratio, seed=seed
        )
        # Ensure any remaining non-heldout trajectory sessions are assigned deterministically to train
        for t in trajectories:
            sid = str(t.get("session_id") or "")
            if sid and sid not in forbidden_heldout_sessions and sid not in val_sessions:
                train_sessions.add(sid)

        for row in eligible_sft:
            if row["metadata"]["session_id"] in val_sessions:
                sft_val.append(row)
            else:
                sft_train.append(row)
    else:
        # Single-session corpus fallback: hash-stratify by prompt hash so zero prompt leakage occurs
        split_strategy = "prompt_hash_fallback_single_session"
        train_sessions = set(all_eligible_sessions)
        val_sessions = set()
        prompt_groups: dict[str, list[dict[str, Any]]] = {}
        for row in eligible_sft:
            prompt_groups.setdefault(row["metadata"]["prompt_hash"], []).append(row)
        ordered_phs = sorted(
            prompt_groups.keys(),
            key=lambda ph: hashlib.sha256(f"{seed}|{ph}".encode("utf-8")).hexdigest(),
        )
        if len(ordered_phs) >= 2:
            n_val_groups = min(len(ordered_phs) - 1, max(1, round(len(ordered_phs) * val_ratio)))
            val_prompt_hashes_fallback = set(ordered_phs[:n_val_groups])
        for ph, rows in prompt_groups.items():
            if ph in val_prompt_hashes_fallback:
                sft_val.extend(rows)
            else:
                sft_train.extend(rows)

    # Synthesize DPO train/val strictly within each partition so ZERO cross-split leakage is possible
    clean_trajs = [
        t for t in trajectories if str(t.get("session_id") or "") not in forbidden_heldout_sessions
    ]

    if split_strategy == "session_grouped":
        train_trajs = [t for t in clean_trajs if t["session_id"] in train_sessions]
        val_trajs = [t for t in clean_trajs if t["session_id"] in val_sessions]
    else:
        train_trajs = []
        val_trajs = []
        for t in clean_trajs:
            rid = t["record_id"]
            p_msgs = prompts_by_record.get(rid, (None, ""))[0]
            ph = _prompt_hash(p_msgs, tools=t.get("tools") or None) if p_msgs else ""
            if ph and ph in val_prompt_hashes_fallback:
                val_trajs.append(t)
            else:
                train_trajs.append(t)

    # Ensure prompts_by_record has entries for any SFT rows loaded incrementally
    eff_prompts = dict(prompts_by_record)
    for row in eligible_sft:
        rid = row["candidate_id"]
        if rid not in eff_prompts:
            eff_prompts[rid] = (extract_prompt_messages(row["messages"]), str(row["metadata"].get("prompt_source") or "reconstructed"))

    dpo_train_raw = dpo_builder(train_trajs, eff_prompts, max_pairs_per_chosen=max_dpo_pairs_per_chosen)
    dpo_val_raw = dpo_builder(val_trajs, eff_prompts, max_pairs_per_chosen=max_dpo_pairs_per_chosen)

    dpo_validator = validate_same_prompt_dpo_pair or _default_validate_same_prompt_dpo_pair

    def _filter_and_tag_dpo(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for p in pairs:
            ok_same_prompt, _same_prompt_reasons = dpo_validator(p)
            if not ok_same_prompt:
                excluded_counts["dpo_cross_turn_mismatch"] += 1
                continue

            md = dict(p.get("metadata") or {})
            ch_prov = md.get("chosen_provenance") or {}
            rej_prov = md.get("rejected_provenance") or {}
            csid = str(ch_prov.get("session_id") or "")
            rsid = str(rej_prov.get("session_id") or "")
            if not csid or csid in forbidden_heldout_sessions or rsid in forbidden_heldout_sessions:
                excluded_counts["dpo_heldout"] += 1
                continue

            ch_rid = str((p.get("chosen") or {}).get("record_id") or f"{csid}:{ch_prov.get('task_id', '')}")
            ch_traj = traj_by_id.get(ch_rid)
            if ch_traj is not None:
                if ch_traj.get("state") != "SUCCEEDED":
                    excluded_counts["dpo_chosen_non_succeeded"] += 1
                    continue
                ch_safety = ch_traj.get("safety") or {}
                if ch_safety.get("error_flag") or ch_safety.get("friendly_fire_flag"):
                    excluded_counts["dpo_chosen_unsafe"] += 1
                    continue

            p_msgs = p.get("prompt_messages") or []
            ch_content = str((p.get("chosen") or {}).get("content") or "").strip()
            rej_content = str((p.get("rejected") or {}).get("content") or "").strip()
            if not p_msgs or not ch_content or not rej_content:
                excluded_counts["dpo_empty"] += 1
                continue
            if detect_friendly_fire_text(ch_content):
                excluded_counts["dpo_chosen_unsafe"] += 1
                continue

            ak_counts = (ch_traj or {}).get("order_action_kind_counts") or {}
            concrete_actions = sorted(
                str(ak) for ak, cnt in ak_counts.items() if str(ak) in preferred_concrete_actions and int(cnt or 0) > 0
            )
            has_concrete = bool(concrete_actions)
            ph = _prompt_hash(p_msgs, tools=p.get("tools") or None)
            enriched = dict(p)
            enriched["has_concrete_orders"] = has_concrete
            enriched["concrete_order_actions"] = concrete_actions
            enriched["metadata"] = {
                **md,
                "has_concrete_orders": has_concrete,
                "concrete_order_actions": concrete_actions,
                "prompt_hash": ph,
            }
            kept.append(enriched)
        return kept

    dpo_train = _filter_and_tag_dpo(dpo_train_raw)
    dpo_val = _filter_and_tag_dpo(dpo_val_raw)
    if relabel_zero_thinking:
        for pair_list in (dpo_train, dpo_val):
            for pair in pair_list:
                ch_rc = bool(str((pair.get("chosen") or {}).get("reasoning_content") or "").strip())
                rej_rc = bool(str((pair.get("rejected") or {}).get("reasoning_content") or "").strip())
                if not ch_rc and not rej_rc:
                    pair["reasoning_effort"] = "none"

    # Enforce strict ZERO prompt-hash leakage between train and val (across both SFT and DPO)
    train_prompt_hashes = (
        {r["metadata"]["prompt_hash"] for r in sft_train}
        | {r["metadata"]["prompt_hash"] for r in dpo_train}
    )
    val_prompt_collisions_removed = 0
    sft_val_clean: list[dict[str, Any]] = []
    for r in sft_val:
        if r["metadata"]["prompt_hash"] in train_prompt_hashes:
            val_prompt_collisions_removed += 1
        else:
            sft_val_clean.append(r)
    sft_val = sft_val_clean

    dpo_val_clean: list[dict[str, Any]] = []
    for r in dpo_val:
        if r["metadata"]["prompt_hash"] in train_prompt_hashes:
            val_prompt_collisions_removed += 1
        else:
            dpo_val_clean.append(r)
    dpo_val = dpo_val_clean

    # Deterministic priority sorting (preferred concrete gold -> silver -> briefing -> directive)
    prio_rank = {"preferred_concrete": 0, "grounded_briefing": 1, "directive_only": 2}
    tier_rank = {"gold": 0, "silver": 1}

    def _sft_sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        return (
            prio_rank.get(r["split_priority"], 3),
            tier_rank.get(r["quality_tier"], 2),
            -float(r["execution_reward"]),
            r["metadata"]["game"],
            r["metadata"]["session_id"],
            r["candidate_id"],
        )

    def _dpo_sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        md = r["metadata"]
        return (
            0 if r.get("has_concrete_orders") else 1,
            -float(md.get("reward_margin") or 0.0),
            str(md.get("game") or ""),
            str(md.get("mode") or ""),
            str(r.get("pair_id") or ""),
        )

    sft_train.sort(key=_sft_sort_key)
    sft_val.sort(key=_sft_sort_key)
    dpo_train.sort(key=_dpo_sort_key)
    dpo_val.sort(key=_dpo_sort_key)

    # Hard leakage & hygiene assertions BEFORE writing any split file
    actual_train_sids = (
        {r["metadata"]["session_id"] for r in sft_train}
        | {r["metadata"]["chosen_provenance"]["session_id"] for r in dpo_train}
        | {r["metadata"]["rejected_provenance"]["session_id"] for r in dpo_train}
    )
    actual_val_sids = (
        {r["metadata"]["session_id"] for r in sft_val}
        | {r["metadata"]["chosen_provenance"]["session_id"] for r in dpo_val}
        | {r["metadata"]["rejected_provenance"]["session_id"] for r in dpo_val}
    )
    session_overlap = actual_train_sids & actual_val_sids
    if split_strategy == "session_grouped" and session_overlap:
        raise AssertionError(f"SESSION LEAKAGE between train and val splits: {sorted(session_overlap)}")

    final_train_phs = (
        {r["metadata"]["prompt_hash"] for r in sft_train}
        | {r["metadata"]["prompt_hash"] for r in dpo_train}
    )
    final_val_phs = (
        {r["metadata"]["prompt_hash"] for r in sft_val}
        | {r["metadata"]["prompt_hash"] for r in dpo_val}
    )
    prompt_overlap = final_train_phs & final_val_phs
    if prompt_overlap:
        raise AssertionError(f"PROMPT LEAKAGE between train and val splits: {len(prompt_overlap)} overlapping prompts")

    for label, rows in (
        ("sft_train", sft_train),
        ("sft_val", sft_val),
        ("dpo_train", dpo_train),
        ("dpo_val", dpo_val),
    ):
        assert_zero_leakage(rows, label)
        assert_zero_secrets(rows, label)

    cross_turn_entity_mismatches = 0
    for label, dpo_rows_checked in (("dpo_train", dpo_train), ("dpo_val", dpo_val)):
        for idx, pair in enumerate(dpo_rows_checked):
            ok_pair, pair_reasons = dpo_validator(pair)
            if not ok_pair:
                cross_turn_entity_mismatches += 1
                raise AssertionError(f"CROSS-TURN DPO MISMATCH in {label}[{idx}]: {pair_reasons}")

    all_dpo_pairs = dpo_train + dpo_val
    same_prompt_pairs = sum(1 for p in all_dpo_pairs if (p.get("metadata") or {}).get("same_prompt") is True)
    observed_same_prompt_pairs = sum(
        1 for p in all_dpo_pairs if (p.get("metadata") or {}).get("pair_source") == "observed_same_prompt"
    )
    synthetic_same_prompt_pairs = sum(
        1 for p in all_dpo_pairs if (p.get("metadata") or {}).get("pair_source") == "synthetic_same_prompt"
    )

    def _summarize_sft(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "sessions": sorted({r["metadata"]["session_id"] for r in rows}),
            "by_game": dict(sorted(Counter(r["metadata"]["game"] for r in rows).items())),
            "by_mode": dict(sorted(Counter(r["metadata"]["mode"] for r in rows).items())),
            "by_quality_tier": dict(sorted(Counter(r["quality_tier"] for r in rows).items())),
            "by_split_priority": dict(sorted(Counter(r["split_priority"] for r in rows).items())),
            "concrete_order_turns": sum(1 for r in rows if r["has_concrete_orders"]),
            "concrete_order_action_counts": dict(
                sorted(Counter(a for r in rows for a in r["concrete_order_actions"]).items())
            ),
        }

    def _summarize_dpo(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "sessions": sorted(
                {r["metadata"]["chosen_provenance"]["session_id"] for r in rows}
                | {r["metadata"]["rejected_provenance"]["session_id"] for r in rows}
            ),
            "by_game": dict(sorted(Counter(r["metadata"]["game"] for r in rows).items())),
            "by_mode": dict(sorted(Counter(r["metadata"]["mode"] for r in rows).items())),
            "by_pairing_strategy": dict(
                sorted(Counter(r["metadata"].get("pairing_strategy", "unknown") for r in rows).items())
            ),
            "concrete_order_pairs": sum(1 for r in rows if r.get("has_concrete_orders")),
        }

    split_manifest: dict[str, Any] = {
        "schema_version": schema_version,
        "generated_at_utc": _utc_now(),
        "split_strategy": split_strategy,
        "seed": seed,
        "val_ratio_target": val_ratio,
        "preferred_concrete_order_actions": sorted(preferred_concrete_actions),
        "compatible_trainer": "train/train_qlora.py",
        "files": {
            "sft_train": str(out_dir / "sft_train.jsonl"),
            "sft_val": str(out_dir / "sft_val.jsonl"),
            "dpo_train": str(out_dir / "dpo_train.jsonl"),
            "dpo_val": str(out_dir / "dpo_val.jsonl"),
        },
        "train_sessions": sorted(actual_train_sids),
        "val_sessions": sorted(actual_val_sids),
        "splits": {
            "sft_train": _summarize_sft(sft_train),
            "sft_val": _summarize_sft(sft_val),
            "dpo_train": _summarize_dpo(dpo_train),
            "dpo_val": _summarize_dpo(dpo_val),
        },
        "hygiene": {
            "heldout_leaks": 0,
            "secret_pattern_matches": 0,
            "train_val_session_overlap": len(session_overlap),
            "train_val_prompt_overlap": len(prompt_overlap),
            "val_prompt_collisions_removed": val_prompt_collisions_removed,
            "cross_turn_entity_mismatches": cross_turn_entity_mismatches,
            "same_prompt_pairs": same_prompt_pairs,
            "observed_same_prompt_pairs": observed_same_prompt_pairs,
            "synthetic_same_prompt_pairs": synthetic_same_prompt_pairs,
            "excluded_counts": dict(sorted(excluded_counts.items())),
        },
    }

    assert_zero_leakage([split_manifest], "split_manifest")
    assert_zero_secrets([split_manifest], "split_manifest")

    for fname, rows in (
        ("sft_train.jsonl", sft_train),
        ("sft_val.jsonl", sft_val),
        ("dpo_train.jsonl", dpo_train),
        ("dpo_val.jsonl", dpo_val),
    ):
        path = out_dir / fname
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (out_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return split_manifest
