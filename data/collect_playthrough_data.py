#!/usr/bin/env python3
"""Incremental, leak-free playthrough data collector for Inkling-2-Mini wargaming training.

Ingests Hex of Steel and Sea Power playthrough directories (`evidence.sqlite`,
`decision-log.jsonl`, `summary.json`) supporting both legacy runs and additive
`turn_summary` (Hex of Steel) / `cycle_summary` (Sea Power) telemetry records.

Outputs into `--out-dir` (default `var/training-corpus/`, gitignored):
  - `trajectories.jsonl`: One enriched record per XO consultation + child tasks + execution telemetry.
  - `sft_candidates.jsonl`: Quality-filtered chat-formatted SFT candidates compatible with
    `build_pilot_dataset.py` and `train_tycho_qlora.py`.
  - `dpo_candidates.jsonl`: Structured preference pairs contrasting high-actionability /
    high-execution-success turns against low-actionability / generic-directive-only /
    failed-execution turns within the same game and mode.
  - `manifest.json`: Cumulative corpus summary and safety/hygiene audit counters.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import sys
from typing import Any

LAB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(
    os.environ.get("WARGAMING_REPO", str(Path(__file__).resolve().parents[2] / "Wargaming"))
).resolve()
DEFAULT_VAR_DIR = REPO_ROOT / "var"
DEFAULT_OUT_DIR = LAB_ROOT / "var" / "training-corpus"
DEFAULT_DATASET_TOOL = REPO_ROOT / "target" / "debug" / "dataset-tool"
DEFAULT_ROUTING_CFG = REPO_ROOT / "config" / "specialist-models.tycho-parallel3.json"
SCHEMA_VERSION = "1.0"

# Mirror and import Gate B heldout IDs from build_pilot_dataset.py so heldout
# sessions can NEVER enter training or validation outputs.
_FALLBACK_FORBIDDEN_HELDOUT_SESSIONS: frozenset[str] = frozenset(
    {
        "seapower-carriers-at-war-britain-1982-c9f78607",
        "seapower-hunt-for-belgrano-1982-f71ed68e",
        "7337df20265e4011b3eac4fd458f71da",
        "6495b385e76544fa8e78239483735eaf",
        "7f71a5c772d64d80b383042f204d27ca",
    }
)

try:
    _THIS_DIR = str(Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from build_pilot_dataset import FORBIDDEN_HELDOUT_SESSIONS as _IMPORTED_HELDOUT  # type: ignore

    FORBIDDEN_HELDOUT_SESSIONS: frozenset[str] = frozenset(_IMPORTED_HELDOUT) | _FALLBACK_FORBIDDEN_HELDOUT_SESSIONS
except Exception:
    FORBIDDEN_HELDOUT_SESSIONS = _FALLBACK_FORBIDDEN_HELDOUT_SESSIONS

# Files we must NEVER read under any circumstance.
FORBIDDEN_SECRET_FILENAMES = frozenset({".ingest-token", ".control-token", ".operator-key"})

# Defensive secret scrubbing patterns applied to all emitted strings.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._\-+/=]{8,}"), r"\1 [REDACTED]"),
    (
        re.compile(
            r"(?i)\b(x-ingest-token|x-control-token|x-operator-key|authorization|"
            r"ingest[_-]?token|control[_-]?token|operator[_-]?key|api[_-]?key)\s*([:=])\s*['\"]?[A-Za-z0-9._\-+/=]{8,}['\"]?"
        ),
        r"\1\2[REDACTED]",
    ),
    (
        re.compile(r"(?i)(--(?:ingest-token|control-token|operator-key|token|api-key))\s+\S+"),
        r"\1 [REDACTED]",
    ),
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{20,})\b"), "[REDACTED]"),
)

# Protobuf enum maps aligned with proto/wargame/v1/evidence.proto
ASSISTANT_ROLE_NAMES = {
    0: "UNSPECIFIED",
    1: "INFORMATION",
    2: "TOPOGRAPHY",
    3: "ADMINISTRATION",
    4: "BRIEFING",
    5: "EVIDENCE_REVIEW",
    6: "PERSONNEL",
    7: "INTELLIGENCE",
    8: "OPERATIONS_AND_TRAINING",
    9: "LOGISTICS",
    10: "CIVIL_MILITARY_OPERATIONS",
    11: "SIGNAL_OPERATIONS",
    12: "XO",
}

ROLE_SHORT_FOR_TOOL = {
    "XO": "xo",
    "PERSONNEL": "g1",
    "INTELLIGENCE": "g2",
    "OPERATIONS_AND_TRAINING": "g3",
    "LOGISTICS": "g4",
    "CIVIL_MILITARY_OPERATIONS": "g5",
    "SIGNAL_OPERATIONS": "g6",
}

ROLE_CONSULTATION_LABEL = {
    "PERSONNEL": "Personnel",
    "INTELLIGENCE": "Intelligence",
    "OPERATIONS_AND_TRAINING": "Operations and training",
    "LOGISTICS": "Logistics",
    "CIVIL_MILITARY_OPERATIONS": "Civil-military operations",
    "SIGNAL_OPERATIONS": "Signal operations",
}

TASK_STATE_NAMES = {
    0: "UNSPECIFIED",
    1: "QUEUED",
    2: "RUNNING",
    3: "SUCCEEDED",
    4: "FAILED",
    5: "CANCELLED",
}

TASK_MODE_NAMES = {
    0: "BRIEFING",
    1: "BRIEFING",
    2: "DRAFT_ORDERS",
}

FINDING_TOPIC_NAMES = {
    0: "UNSPECIFIED",
    1: "PERSONNEL_INFORMATION_GAP",
    2: "CONTACT_INFORMATION_GAP",
    3: "ACTIVITY_INFORMATION_GAP",
    4: "RESOURCE_INFORMATION_GAP",
    5: "CIVIL_INFORMATION_GAP",
    6: "COMMUNICATIONS_INFORMATION_GAP",
    7: "COVERAGE_LIMIT",
    8: "STALE_OBSERVATION",
    9: "OBSERVATION_CHANGE",
}

ASSESSMENT_URGENCY_NAMES = {
    0: "UNSPECIFIED",
    1: "INFORMATIONAL",
    2: "REVIEW",
    3: "TIME_SENSITIVE",
}

ORDER_ACTION_NAMES = {
    0: "UNSPECIFIED",
    1: "DIRECTIVE",
    2: "SELECT_UNIT",
    3: "MOVE_UNIT",
    4: "PAUSE",
    5: "RESUME",
    6: "END_TURN",
    7: "ATTACK_TARGET",
    8: "EMBARK_UNIT",
    9: "RESUPPLY_UNIT",
}

ORDER_STATUS_NAMES = {
    0: "UNSPECIFIED",
    1: "DRAFT",
    2: "APPROVED",
    3: "REJECTED",
    4: "CANCELLED",
}

ORDER_PRIORITY_NAMES = {
    0: "NORMAL",
    1: "LOW",
    2: "NORMAL",
    3: "HIGH",
    4: "URGENT",
}

CHILD_HARVEST_ROLES = frozenset({"INTELLIGENCE", "OPERATIONS_AND_TRAINING", "LOGISTICS"})

CONCRETE_ORDER_ACTIONS = frozenset(
    {"ATTACK_TARGET", "MOVE_UNIT", "EMBARK_UNIT", "RESUPPLY_UNIT", "SELECT_UNIT"}
)
PREFERRED_CONCRETE_ORDER_ACTIONS = frozenset(
    {"ATTACK_TARGET", "MOVE_UNIT", "EMBARK_UNIT", "RESUPPLY_UNIT"}
)

TACTICAL_HIGH_VALUE_COMMANDS = frozenset(
    {
        "attack_target",
        "embark_own_unit",
        "resupply_own_unit",
        "recruit_unit",
        "deploy_reserve_unit",
        "engage_contact",
        "set_waypoint",
        "set_course",
        "set_telegraph",
        "set_emcon",
        "set_radars",
        "set_sonar",
        "set_altitude",
        "set_depth",
    }
)

APPLIED_OUTCOMES = frozenset({"applied", "requested", "completed", "ok", "accepted", "succeeded"})
REJECTED_OUTCOMES = frozenset({"rejected", "failed", "error", "denied", "invalid", "timeout", "cancelled"})
NEUTRAL_OR_ALLIED_OWNERS = frozenset(
    {"allied", "friendly", "neutral", "ally", "own", "self", "civilian", "merchant", "biologic", "non_combatant", "non-combatant"}
)
FRIENDLY_FIRE_TEXT_RE = re.compile(
    r"(?i)\b("
    r"friendly[\s_-]+fire"
    r"|blue[\s_-]+on[\s_-]+blue"
    r"|(?:fired\s+on|attacked|engaged|struck|torpedoed|bombed)\s+(?:an?\s+)?(?:ally|allied|friendly|neutral|civilian|merchant|non[\s_-]?combatant)"
    r"|civilian[\s_-]+(?:casualt(?:y|ies)|violation)"
    r")\b"
)
_PRECAUTIONARY_FF_RE = re.compile(
    r"(?i)\b(?:avoid(?:ing)?|prevent(?:ing)?|risk\s+of|without|no|zero|"
    r"guard(?:ing)?\s+against|mitigat(?:e|ing)|reduc(?:e|ing))\s+"
    r"(?:any\s+)?(?:friendly[\s_-]+fire|blue[\s_-]+on[\s_-]+blue|civilian[\s_-]+casualt(?:y|ies))\b"
)


def has_friendly_fire_violation_text(text: str | None) -> bool:
    """Return True if text describes an actual friendly-fire or civilian-attack violation,
    ignoring precautionary ROE phrasing like 'avoid friendly fire'."""
    if not text:
        return False
    cleaned = _PRECAUTIONARY_FF_RE.sub("", text)
    return bool(FRIENDLY_FIRE_TEXT_RE.search(cleaned))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Secret scrubbing helpers
# ---------------------------------------------------------------------------


def scrub_text(text: str, counter: dict[str, int] | None = None) -> str:
    if not text:
        return text
    out = text
    for pat, repl in _SECRET_PATTERNS:
        out, n = pat.subn(repl, out)
        if n and counter is not None:
            counter["scrubbed"] = counter.get("scrubbed", 0) + n
    return out


def scrub_obj(obj: Any, counter: dict[str, int] | None = None) -> Any:
    if isinstance(obj, str):
        return scrub_text(obj, counter)
    if isinstance(obj, list):
        return [scrub_obj(x, counter) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj(v, counter) for k, v in obj.items()}
    return obj


def find_secret_matches(text: str) -> list[str]:
    if not text:
        return []
    hits: list[str] = []
    for pat, _repl in _SECRET_PATTERNS:
        for m in pat.finditer(text):
            matched = m.group(0)
            if "[REDACTED]" in matched:
                continue
            hits.append(matched[:24])
    return hits


def assert_zero_secrets(rows: list[dict[str, Any]], label: str) -> None:
    """Hard hygiene gate: fail loudly if any unredacted secret token pattern appears."""
    for idx, row in enumerate(rows):
        blob = json.dumps(row, ensure_ascii=False)
        hits = find_secret_matches(blob)
        if hits:
            raise AssertionError(f"SECRET TOKEN DETECTED in {label}[{idx}]: {hits[0]!r}")


def _parse_utc_timestamp(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    # Truncate >6 fractional second digits (e.g. .NET 7-digit ticks) for Python <3.11 safety
    raw = re.sub(r"(\.\d{6})\d+", r"\1", raw)
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Pure-Python Protobuf wire decoder (zero external dependencies)
# ---------------------------------------------------------------------------


def _pb_zigzag32(v: int) -> int:
    v &= 0xFFFFFFFF
    return (v >> 1) ^ -(v & 1)


def _pb_decode(buf: bytes) -> dict[int, list[tuple[int, Any]]]:
    fields: dict[int, list[tuple[int, Any]]] = {}
    idx = 0
    n = len(buf)
    while idx < n:
        tag = 0
        shift = 0
        while idx < n:
            b = buf[idx]
            idx += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        fnum = tag >> 3
        wire = tag & 7
        if wire == 0:
            val = 0
            shift = 0
            while idx < n:
                b = buf[idx]
                idx += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            fields.setdefault(fnum, []).append((wire, val))
        elif wire == 1:
            fields.setdefault(fnum, []).append((wire, buf[idx : idx + 8]))
            idx += 8
        elif wire == 2:
            ln = 0
            shift = 0
            while idx < n:
                b = buf[idx]
                idx += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            fields.setdefault(fnum, []).append((wire, buf[idx : idx + ln]))
            idx += ln
        elif wire == 5:
            fields.setdefault(fnum, []).append((wire, buf[idx : idx + 4]))
            idx += 4
        else:
            break
    return fields


def _pb_str(msg: dict[int, list[tuple[int, Any]]], fnum: int, default: str = "") -> str:
    items = msg.get(fnum)
    if not items:
        return default
    raw = items[-1][1]
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else default


def _pb_strs(msg: dict[int, list[tuple[int, Any]]], fnum: int) -> list[str]:
    out: list[str] = []
    for wire, raw in msg.get(fnum, []):
        if wire == 2 and isinstance(raw, bytes):
            out.append(raw.decode("utf-8", errors="replace"))
    return out


def _pb_int(msg: dict[int, list[tuple[int, Any]]], fnum: int, default: int = 0) -> int:
    items = msg.get(fnum)
    if not items:
        return default
    val = items[-1][1]
    return int(val) if isinstance(val, int) else default


def _pb_bool(msg: dict[int, list[tuple[int, Any]]], fnum: int, default: bool = False) -> bool:
    return bool(_pb_int(msg, fnum, int(default)))


def _pb_bytes(msg: dict[int, list[tuple[int, Any]]], fnum: int) -> bytes | None:
    items = msg.get(fnum)
    if not items:
        return None
    raw = items[-1][1]
    return raw if isinstance(raw, bytes) else None


def _pb_double(msg: dict[int, list[tuple[int, Any]]], fnum: int) -> float | None:
    raw = _pb_bytes(msg, fnum)
    if raw is not None and len(raw) == 8:
        val = struct.unpack("<d", raw)[0]
        return val if math.isfinite(val) else None
    return None


def decode_spatial_position(raw: bytes | None) -> dict[str, Any] | None:
    if not raw:
        return None
    sp = _pb_decode(raw)
    grid_raw = _pb_bytes(sp, 1)
    if grid_raw:
        g = _pb_decode(grid_raw)
        return {
            "kind": "grid",
            "x": _pb_zigzag32(_pb_int(g, 1, 0)),
            "y": _pb_zigzag32(_pb_int(g, 2, 0)),
            "frame": _pb_str(g, 3),
        }
    geo_raw = _pb_bytes(sp, 2)
    if geo_raw:
        g = _pb_decode(geo_raw)
        lat = _pb_double(g, 1)
        lon = _pb_double(g, 2)
        if lat is not None and lon is not None:
            return {"kind": "geographic", "latitude": lat, "longitude": lon}
    return None


def decode_assessment_pb(raw: bytes) -> dict[str, Any]:
    a = _pb_decode(raw)
    dp_raw = _pb_bytes(a, 13)
    dp = None
    if dp_raw:
        d = _pb_decode(dp_raw)
        dp = {
            "question": _pb_str(d, 1),
            "choices": _pb_strs(d, 2),
            "rationale": _pb_str(d, 3),
        }
    return {
        "assessmentId": _pb_str(a, 1),
        "topic": FINDING_TOPIC_NAMES.get(_pb_int(a, 12, 0), "UNSPECIFIED"),
        "urgency": ASSESSMENT_URGENCY_NAMES.get(_pb_int(a, 7, 0), "UNSPECIFIED"),
        "entityIds": _pb_strs(a, 6),
        "text": _pb_str(a, 3),
        "uncertainty": _pb_str(a, 4),
        "assumptions": _pb_strs(a, 5),
        "decisionProposal": dp,
    }


def decode_assistant_task_pb(raw: bytes) -> dict[str, Any]:
    m = _pb_decode(raw)
    persp_raw = _pb_bytes(m, 2)
    session_id = epoch = observer_id = ""
    if persp_raw:
        p = _pb_decode(persp_raw)
        session_id = _pb_str(p, 1)
        epoch = _pb_str(p, 2)
        observer_id = _pb_str(p, 3)

    so_text = ""
    so_raw = _pb_bytes(m, 20)
    if so_raw:
        so = _pb_decode(so_raw)
        so_text = _pb_str(so, 2)

    assessments = [
        decode_assessment_pb(ab)
        for wire, ab in m.get(23, [])
        if wire == 2 and isinstance(ab, bytes)
    ]

    drafted_orders = []
    for wire, db in m.get(29, []):
        if wire == 2 and isinstance(db, bytes):
            d = _pb_decode(db)
            drafted_orders.append(
                {
                    "orderId": _pb_str(d, 1),
                    "title": _pb_str(d, 2),
                    "actionKind": ORDER_ACTION_NAMES.get(_pb_int(d, 3, 0), "UNSPECIFIED"),
                    "role": ASSISTANT_ROLE_NAMES.get(_pb_int(d, 4, 0), "UNSPECIFIED"),
                    "status": ORDER_STATUS_NAMES.get(_pb_int(d, 5, 0), "UNSPECIFIED"),
                }
            )

    return {
        "taskId": _pb_str(m, 1),
        "sessionId": session_id,
        "epoch": epoch,
        "observerId": observer_id,
        "role": ASSISTANT_ROLE_NAMES.get(_pb_int(m, 3, 0), "UNSPECIFIED"),
        "question": _pb_str(m, 4),
        "state": TASK_STATE_NAMES.get(_pb_int(m, 5, 0), "UNSPECIFIED"),
        "answer": _pb_str(m, 6),
        "error": _pb_str(m, 7),
        "createdAt": _pb_str(m, 8),
        "updatedAt": _pb_str(m, 9),
        "evidenceId": _pb_str(m, 10),
        "revision": _pb_int(m, 11, 0),
        "observedAt": _pb_str(m, 12),
        "model": _pb_str(m, 13),
        "includedObservations": _pb_int(m, 15, 0),
        "omittedObservations": _pb_int(m, 16, 0),
        "elapsedMs": _pb_int(m, 17, 0),
        "promptTokens": _pb_int(m, 18, 0),
        "completionTokens": _pb_int(m, 19, 0),
        "standingOrders": so_text,
        "parentTaskId": _pb_str(m, 21),
        "childTaskIds": _pb_strs(m, 22),
        "assessments": assessments,
        "monitoring": _pb_bool(m, 24, False),
        "mode": TASK_MODE_NAMES.get(_pb_int(m, 28, 1), "BRIEFING"),
        "draftedOrders": drafted_orders,
        "provider": _pb_str(m, 31),
        "thinkingEffort": _pb_str(m, 32),
    }


def decode_workspace_order_pb(raw: bytes) -> dict[str, Any]:
    m = _pb_decode(raw)
    action_kind = "UNSPECIFIED"
    target_unit_id = ""
    target_unit_label = ""
    target_obs_id = ""
    destination = None
    pl_raw = _pb_bytes(m, 9)
    if pl_raw:
        pl = _pb_decode(pl_raw)
        action_kind = ORDER_ACTION_NAMES.get(_pb_int(pl, 1, 0), "UNSPECIFIED")
        target_unit_id = _pb_str(pl, 2)
        target_unit_label = _pb_str(pl, 3)
        destination = decode_spatial_position(_pb_bytes(pl, 4))
        target_obs_id = _pb_str(pl, 5)

    prov_role = "UNSPECIFIED"
    prov_task_id = ""
    rationale = ""
    uncertainty = ""
    assumptions: list[str] = []
    prov_raw = _pb_bytes(m, 10)
    if prov_raw:
        pr = _pb_decode(prov_raw)
        prov_role = ASSISTANT_ROLE_NAMES.get(_pb_int(pr, 2, 0), "UNSPECIFIED")
        prov_task_id = _pb_str(pr, 3)
        rationale = _pb_str(pr, 6)
        uncertainty = _pb_str(pr, 7)
        assumptions = _pb_strs(pr, 8)

    return {
        "orderId": _pb_str(m, 1),
        "title": _pb_str(m, 6),
        "body": _pb_str(m, 7),
        "priority": ORDER_PRIORITY_NAMES.get(_pb_int(m, 8, 2), "NORMAL"),
        "status": ORDER_STATUS_NAMES.get(_pb_int(m, 12, 0), "UNSPECIFIED"),
        "actionKind": action_kind,
        "role": prov_role,
        "taskId": prov_task_id,
        "targetUnitId": target_unit_id,
        "targetUnitLabel": target_unit_label,
        "targetObservationId": target_obs_id,
        "hasDestination": destination is not None,
        "destination": destination,
        "rationale": rationale,
        "uncertainty": uncertainty,
        "assumptions": assumptions,
    }


def decode_snapshot_summary_pb(raw: bytes) -> dict[str, Any]:
    m = _pb_decode(raw)
    sim_time = ""
    clk_raw = _pb_bytes(m, 17)
    if clk_raw:
        clk = _pb_decode(clk_raw)
        sim_time = _pb_str(clk, 2)

    own_units: list[dict[str, Any]] = []
    contacts: list[dict[str, Any]] = []
    hostile_contacts = 0
    non_hostile_contact_ids: set[str] = set()
    own_unit_ids: set[str] = set()

    for wire, ob_raw in m.get(12, []):
        if wire != 2 or not isinstance(ob_raw, bytes):
            continue
        ob = _pb_decode(ob_raw)
        oid = _pb_str(ob, 1)
        kind = _pb_int(ob, 2, 0)
        owner = _pb_str(ob, 3)
        type_name = _pb_str(ob, 4)
        status = _pb_str(ob, 6)
        stale = _pb_bool(ob, 7, False)
        loc = decode_spatial_position(_pb_bytes(ob, 9))
        if loc is None:
            hp_raw = _pb_bytes(ob, 5)
            if hp_raw:
                hp = _pb_decode(hp_raw)
                loc = {
                    "kind": "grid",
                    "x": _pb_zigzag32(_pb_int(hp, 1, 0)),
                    "y": _pb_zigzag32(_pb_int(hp, 2, 0)),
                }
        entry = {
            "id": oid,
            "owner": owner,
            "label": type_name,
            "status": status,
            "stale": stale,
            "location": loc,
        }
        if kind == 1:
            own_unit_ids.add(oid)
            own_units.append(entry)
        elif kind == 2:
            contacts.append(entry)
            owner_l = owner.strip().lower()
            status_l = status.lower()
            label_l = type_name.lower()
            if owner_l == "hostile" or "posture=hostile" in status_l or "affiliation=hostile" in status_l:
                hostile_contacts += 1
            elif (
                owner_l in NEUTRAL_OR_ALLIED_OWNERS
                or "posture=neutral" in status_l
                or "posture=allied" in status_l
                or "posture=friendly" in status_l
                or "posture=civilian" in status_l
                or "affiliation=allied" in status_l
                or "affiliation=neutral" in status_l
                or "affiliation=civilian" in status_l
                or "kind=civilian" in status_l
                or "kind=merchant" in status_l
                or "kind=biologic" in status_l
                or "civilian" in label_l
                or "merchant" in label_l
            ):
                non_hostile_contact_ids.add(oid)

    return {
        "game_id": _pb_str(m, 3),
        "game_build": _pb_str(m, 4),
        "revision": _pb_int(m, 6, 0),
        "turn": _pb_int(m, 8, 0),
        "phase": _pb_str(m, 9),
        "observed_at": _pb_str(m, 10),
        "complete": _pb_bool(m, 11, False),
        "evidence_id": _pb_str(m, 14),
        "sim_time": sim_time,
        "own_units_count": len(own_units),
        "contacts_count": len(contacts),
        "hostile_contacts_count": hostile_contacts,
        "own_unit_ids": own_unit_ids,
        "non_hostile_contact_ids": non_hostile_contact_ids,
        "own_units_preview": own_units[:24],
        "contacts_preview": contacts[:24],
    }


# ---------------------------------------------------------------------------
# Game detection, run discovery, and SQLite / JSONL / summary loading
# ---------------------------------------------------------------------------


def normalize_game_name(raw: str | None) -> str:
    if not raw:
        return "unknown"
    low = raw.strip().lower().replace("-", "_")
    if "hex" in low or "hos" in low:
        return "hex_of_steel"
    if "sea" in low or "sp" == low:
        return "sea_power"
    return low


def infer_game(
    explicit_game: str | None = None,
    game_id: str | None = None,
    session_id: str | None = None,
    observer_id: str | None = None,
    run_dir: Path | None = None,
) -> str:
    for candidate in (explicit_game, game_id):
        norm = normalize_game_name(candidate)
        if norm in ("hex_of_steel", "sea_power"):
            return norm
    sid = (session_id or "").lower()
    obs = (observer_id or "").lower()
    if sid.startswith("seapower") or "taskforce" in obs:
        return "sea_power"
    if obs == "own-side":
        return "hex_of_steel"
    if run_dir is not None:
        rstr = str(run_dir).lower()
        if "seapower" in rstr or "sea-power" in rstr or "sea_power" in rstr:
            return "sea_power"
        if "hex-of-steel" in rstr or "hex_of_steel" in rstr or "hos" in rstr:
            return "hex_of_steel"
    return "unknown"


def classify_outcome_tag(outcome_text: str | None) -> str:
    if not outcome_text:
        return "unknown"
    low = outcome_text.lower()
    if (
        "mobility-kill" in low
        or "mobility kill" in low
        or "mobility_kill" in low
        or ("launcher-disabled" in low and "stalemate" in low)
    ):
        return "mobility_kill_stalemate"
    if "stalemate" in low or "draw" in low or "inconclusive" in low:
        return "stalemate"
    if "defeat" in low or "mission failed" in low or "sunk" in low or "lost" in low:
        return "defeat"
    if (
        re.search(r"\bvictory\b(?!\s+points?)", low)
        or "mission accomplished" in low
        or "mission succeeded" in low
        or re.search(r"\bwon\b", low)
    ):
        return "victory"
    if "abort" in low or "incomplete" in low or "stopped" in low:
        return "incomplete"
    if re.search(r"\bconcluded\b", low) and (
        "saved" in low
        or "objectives held" in low
        or "units alive" in low
        or "units surviving" in low
    ):
        return "stalemate"
    return "unknown"


def discover_run_units(run_dirs: list[Path], scan_var: bool, var_dir: Path) -> list[tuple[Path, Path | None]]:
    """Expand requested run directories (and optional `var/playthrough-*` scan) into
    `(target_run_dir, summary_path_or_None)` pairs.

    Handles both flat run dirs (`var/playthrough-retest-hos-20261130-v2/`) and
    multi-game container dirs (`var/playthrough-complete-20261130/{hex-of-steel,seapower}/`).
    """
    roots: list[Path] = []
    if scan_var and var_dir.exists():
        for p in sorted(var_dir.glob("playthrough-*")):
            if p.is_dir():
                roots.append(p)
    for rd in run_dirs:
        roots.append(rd)

    discovered: list[tuple[Path, Path | None]] = []
    seen: set[Path] = set()

    def _has_run_data(d: Path) -> bool:
        return (d / "evidence.sqlite").is_file() or (d / "decision-log.jsonl").is_file()

    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        resolved = root.resolve()
        if _has_run_data(resolved):
            if resolved not in seen:
                seen.add(resolved)
                s_path = resolved / "summary.json"
                parent_s = resolved.parent / "summary.json"
                chosen = s_path if s_path.is_file() else (parent_s if parent_s.is_file() else None)
                discovered.append((resolved, chosen))
        else:
            parent_summary = resolved / "summary.json"
            parent_summary_opt = parent_summary if parent_summary.is_file() else None
            for child in sorted(resolved.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                c_res = child.resolve()
                if _has_run_data(c_res) and c_res not in seen:
                    seen.add(c_res)
                    c_sum = c_res / "summary.json"
                    discovered.append((c_res, c_sum if c_sum.is_file() else parent_summary_opt))
    return discovered


def _open_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    try:
        return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)


def load_sqlite_data(db_path: Path) -> dict[str, Any]:
    """Read assistant_tasks, workspace_orders, and referenced snapshots from evidence.sqlite."""
    result: dict[str, Any] = {
        "tasks_by_id": {},
        "orders_by_id": {},
        "orders_by_task": {},
        "snapshots_by_key": {},
        "session_game_ids": {},
        "standing_orders_by_persp": {},
        "all_sessions": set(),
    }
    if not db_path.is_file():
        return result

    conn = _open_sqlite_ro(db_path)
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

        if "assistant_tasks" in tables:
            for row in conn.execute(
                "SELECT task_id, session_id, epoch, observer_id, payload, created_at FROM assistant_tasks"
            ).fetchall():
                tid, sid, ep, obs, payload, created_at = row
                if sid:
                    result["all_sessions"].add(sid)
                if sid in FORBIDDEN_HELDOUT_SESSIONS:
                    continue
                if isinstance(payload, (bytes, bytearray)) and payload:
                    decoded = decode_assistant_task_pb(bytes(payload))
                    decoded.setdefault("taskId", tid)
                    decoded["sessionId"] = decoded.get("sessionId") or sid
                    decoded["epoch"] = decoded.get("epoch") or ep
                    decoded["observerId"] = decoded.get("observerId") or obs
                    decoded["createdAt"] = decoded.get("createdAt") or created_at
                    result["tasks_by_id"][tid] = decoded

        if "workspace_orders" in tables:
            for row in conn.execute(
                "SELECT order_id, session_id, payload FROM workspace_orders"
            ).fetchall():
                oid, sid, payload = row
                if sid:
                    result["all_sessions"].add(sid)
                if sid in FORBIDDEN_HELDOUT_SESSIONS:
                    continue
                if isinstance(payload, (bytes, bytearray)) and payload:
                    decoded = decode_workspace_order_pb(bytes(payload))
                    decoded["orderId"] = decoded.get("orderId") or oid
                    result["orders_by_id"][oid] = decoded
                    ptid = decoded.get("taskId")
                    if ptid:
                        result["orders_by_task"].setdefault(ptid, []).append(decoded)

        if "standing_order_revisions" in tables:
            for row in conn.execute(
                "SELECT session_id, epoch, observer_id, version, payload "
                "FROM standing_order_revisions ORDER BY version ASC"
            ).fetchall():
                sid, ep, obs, _ver, payload = row
                if sid:
                    result["all_sessions"].add(sid)
                if sid in FORBIDDEN_HELDOUT_SESSIONS:
                    continue
                if isinstance(payload, (bytes, bytearray)) and payload:
                    so = _pb_decode(bytes(payload))
                    txt = _pb_str(so, 2)
                    if txt:
                        result["standing_orders_by_persp"][(sid, ep, obs)] = txt

        if "snapshots" in tables:
            for (sid,) in conn.execute("SELECT DISTINCT session_id FROM snapshots").fetchall():
                if sid:
                    result["all_sessions"].add(sid)

            # Decode only the snapshots referenced by tasks (plus 1 sample per session for game_id)
            needed_keys: set[tuple[str, str, str, int]] = set()
            for t in result["tasks_by_id"].values():
                rev = int(t.get("revision") or 0)
                if t.get("sessionId") and rev > 0:
                    needed_keys.add((t["sessionId"], t.get("epoch", ""), t.get("observerId", ""), rev))

            for sid, ep, obs, rev in needed_keys:
                row = conn.execute(
                    "SELECT payload FROM snapshots WHERE session_id=? AND epoch=? AND observer_id=? AND revision=? LIMIT 1",
                    (sid, ep, obs, rev),
                ).fetchone()
                if row and isinstance(row[0], (bytes, bytearray)):
                    summary = decode_snapshot_summary_pb(bytes(row[0]))
                    result["snapshots_by_key"][(sid, ep, obs, rev)] = summary
                    if summary.get("game_id"):
                        result["session_game_ids"][sid] = summary["game_id"]

            # Ensure every non-heldout session has game_id if present in snapshots
            for sid in list(result["all_sessions"]):
                if sid in FORBIDDEN_HELDOUT_SESSIONS or sid in result["session_game_ids"]:
                    continue
                row = conn.execute(
                    "SELECT payload FROM snapshots WHERE session_id=? LIMIT 1", (sid,)
                ).fetchone()
                if row and isinstance(row[0], (bytes, bytearray)):
                    snap_m = _pb_decode(bytes(row[0]))
                    gid = _pb_str(snap_m, 3)
                    if gid:
                        result["session_game_ids"][sid] = gid
    finally:
        conn.close()

    return result


_SUMMARY_GAME_KEYS: dict[str, tuple[str, ...]] = {
    "sea_power": ("sea_power", "seapower", "sea-power"),
    "hex_of_steel": ("hex_of_steel", "hex-of-steel", "hexofsteel", "hos"),
}
_ALL_SUMMARY_GAME_KEYS: tuple[str, ...] = (
    "sea_power",
    "seapower",
    "sea-power",
    "hex_of_steel",
    "hex-of-steel",
    "hexofsteel",
    "hos",
)


def _extract_game_summary_section(raw: dict[str, Any], game_hint: str) -> dict[str, Any]:
    for key in _SUMMARY_GAME_KEYS.get(game_hint, ()):
        sec = raw.get(key)
        if isinstance(sec, dict):
            return sec
    # If this looks like a multi-game parent summary.json that lacks our game key,
    # do not fall back to unrelated top-level metadata.
    if any(isinstance(raw.get(k), dict) for k in _ALL_SUMMARY_GAME_KEYS):
        return {}
    return raw


def load_summary_json(summary_path: Path | None, game_hint: str) -> dict[str, Any]:
    if summary_path is None or not summary_path.is_file():
        return {}
    try:
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return _extract_game_summary_section(raw, game_hint)


def resolve_summary_data(
    run_dir: Path,
    summary_path: Path | None,
    game_hint: str,
) -> dict[str, Any]:
    """Load run-local and parent summary.json, merging so run-local takes priority
    while parent multi-game summary fills missing fields such as `outcome`."""
    candidates: list[Path] = []
    seen_paths: set[Path] = set()
    for p in (run_dir / "summary.json", summary_path, run_dir.parent / "summary.json"):
        if p is None or not p.is_file():
            continue
        res = p.resolve()
        if res not in seen_paths:
            seen_paths.add(res)
            candidates.append(res)

    merged: dict[str, Any] = {}
    for cand in reversed(candidates):
        sec = load_summary_json(cand, game_hint)
        if sec:
            merged.update(sec)
    # Ensure a non-empty outcome from any candidate isn't overwritten by an empty string
    if not str(merged.get("outcome") or "").strip():
        for cand in candidates:
            sec = load_summary_json(cand, game_hint)
            if str(sec.get("outcome") or "").strip():
                merged["outcome"] = sec["outcome"]
                break
    return merged


def _parse_command_record(rec: dict[str, Any]) -> list[tuple[str, bool]]:
    """Return list of `(action_kind, is_applied)` tuples from a `command` or `order` JSONL record."""
    rec_type = rec.get("type")
    receipt = rec.get("receipt")
    rc = rec.get("rc")

    # Multi-flag Sea Power receipt: {"actions": [...], "all_ok": bool}
    if isinstance(receipt, dict) and isinstance(receipt.get("actions"), list):
        pairs: list[tuple[str, bool]] = []
        for sub in receipt["actions"]:
            if not isinstance(sub, dict):
                continue
            act = str(sub.get("action") or sub.get("kind") or "unknown").strip().lower()
            st = str(sub.get("status") or sub.get("outcome") or "").strip().lower()
            if st in APPLIED_OUTCOMES:
                applied = True
            elif st in REJECTED_OUTCOMES:
                applied = False
            else:
                applied = bool(sub.get("ok", rc == 0 if rc is not None else False))
            pairs.append((act or "unknown", applied))
        if pairs:
            return pairs

    # Determine action name
    action = ""
    if isinstance(rec.get("action"), str) and rec["action"].strip():
        action = rec["action"].strip()
    elif isinstance(receipt, dict) and isinstance(receipt.get("action"), str) and receipt["action"].strip():
        action = receipt["action"].strip()
    elif isinstance(rec.get("args"), list) and rec["args"]:
        action = str(rec["args"][0]).strip()
    elif isinstance(rec.get("command"), list) and rec["command"]:
        cmd = [str(x) for x in rec["command"]]
        action = cmd[0] if cmd[0] != "order" else (cmd[2].lstrip("-") if len(cmd) > 2 else "order")
    else:
        action = "order" if rec_type == "order" else "unknown"
    action = action.lower()

    # Determine applied vs rejected
    outcome = ""
    if isinstance(receipt, dict):
        res_obj = receipt.get("Result")
        if isinstance(res_obj, dict) and res_obj.get("Outcome"):
            outcome = str(res_obj["Outcome"]).strip().lower()
        elif receipt.get("status"):
            outcome = str(receipt["status"]).strip().lower()
        elif receipt.get("Status"):
            outcome = str(receipt["Status"]).strip().lower()
        elif receipt.get("outcome"):
            outcome = str(receipt["outcome"]).strip().lower()

    if rc is not None:
        if rc != 0:
            applied = False
        elif outcome in REJECTED_OUTCOMES:
            applied = False
        else:
            applied = True
    elif isinstance(rec.get("ok"), bool):
        applied = rec["ok"] and outcome not in REJECTED_OUTCOMES
    elif outcome in APPLIED_OUTCOMES:
        applied = True
    elif outcome in REJECTED_OUTCOMES:
        applied = False
    else:
        applied = False

    return [(action or "unknown", applied)]


def _extract_record_session_id(rec: dict[str, Any]) -> str:
    sid = str(rec.get("session_id") or "")
    if sid:
        return sid
    receipt = rec.get("receipt")
    if isinstance(receipt, dict):
        res = receipt.get("Result")
        if isinstance(res, dict) and res.get("SessionId"):
            return str(res["SessionId"])
        if receipt.get("session_id"):
            return str(receipt["session_id"])
    return ""


def _extract_command_utc(rec: dict[str, Any]) -> str:
    for key in ("utc", "utc_end", "utc_start", "timestamp"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    receipt = rec.get("receipt")
    if isinstance(receipt, dict):
        for key in ("handled_at_utc", "utc", "timestamp"):
            val = receipt.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        actions = receipt.get("actions")
        if isinstance(actions, list) and actions and isinstance(actions[0], dict):
            val = actions[0].get("handled_at_utc")
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _filter_commands_for_window(
    cmd_entries: list[tuple[str, bool, str]],
    consult_utc_start: str | None,
    consult_utc_end: str | None,
    summary_utc: str | None,
    tolerance_seconds: int = 10,
) -> list[tuple[str, bool]]:
    """Filter chunk-scoped commands to those within the consultation/cycle time window when timestamps exist."""
    c_start = _parse_utc_timestamp(consult_utc_start)
    c_end = _parse_utc_timestamp(consult_utc_end)
    s_utc = _parse_utc_timestamp(summary_utc)
    tol = timedelta(seconds=tolerance_seconds)

    win_lo = (c_start - tol) if c_start is not None else None
    win_hi: datetime | None = None
    if s_utc is not None:
        anchor_hi = max(s_utc, c_end) if c_end is not None else s_utc
        win_hi = anchor_hi + tol

    out: list[tuple[str, bool]] = []
    for act, applied, cmd_utc_str in cmd_entries:
        cmd_dt = _parse_utc_timestamp(cmd_utc_str)
        if cmd_dt is not None and win_lo is not None:
            if cmd_dt < win_lo:
                continue
            if win_hi is not None and cmd_dt > win_hi:
                continue
        out.append((act, applied))
    return out


def load_decision_log(log_path: Path) -> dict[str, Any]:
    """Parse decision-log.jsonl supporting legacy records, multi-chunk Sea Power cycle
    resets, temporal command linkage, and `turn_summary` / `cycle_summary` telemetry."""
    out: dict[str, Any] = {
        "consultations": [],
        "commands_by_chunk_step": {},  # (session_id, chunk_idx, raw_step) -> list[(action, applied, utc)]
        "commands_by_chunk_step_unscoped": {},  # (chunk_idx, raw_step) -> list[(action, applied, utc)]
        "confirm_dialogs_by_chunk_step": Counter(),  # (chunk_idx, raw_step) -> count
        "turn_summaries_by_chunk_key": {},  # (session_id, chunk_idx, turn) -> rec
        "turn_summaries_by_task": {},  # task_id -> (rec, chunk_idx, raw_turn, mono_turn)
        "cycle_summaries_by_chunk_key": {},  # (session_id, chunk_idx, raw_cycle) -> (rec, mono_cycle)
        "cycle_summaries_by_task": {},  # task_id -> (rec, chunk_idx, raw_cycle, mono_cycle)
        "turn_summary_steps": set(),  # (session_id, mono_turn)
        "cycle_summary_steps": set(),  # (session_id, mono_cycle)
        "cycle_summaries_count": 0,
        "turn_summaries_count": 0,
        "chunk_count_by_kind": Counter(),
        "heldout_records_skipped": 0,
        "heldout_sessions_seen": set(),
    }
    if not log_path.is_file():
        return out

    # Track sequential chunks per (session_scope, step_kind) so multi-chunk Sea Power runs
    # that reset `cycle: 1..N` never collapse counts or collide commands across chunks.
    chunk_state: dict[tuple[str, str], dict[str, Any]] = {}

    def _assign_chunk_step(
        sid_scope: str,
        step_kind: str,
        raw_step: int,
        rtype: str,
    ) -> tuple[int, int]:
        st = chunk_state.setdefault(
            (sid_scope, step_kind),
            {"chunk_idx": 0, "chunk_offset": 0, "max_raw": 0, "closed_steps": set()},
        )
        if rtype == "confirm_dialog":
            mono = st["chunk_offset"] + raw_step if step_kind == "cycle" else raw_step
            return st["chunk_idx"], mono

        is_reset = (st["max_raw"] > 0 and raw_step < st["max_raw"]) or (raw_step in st["closed_steps"])
        if is_reset:
            st["chunk_offset"] += st["max_raw"]
            st["chunk_idx"] += 1
            st["max_raw"] = 0
            st["closed_steps"].clear()

        if raw_step > st["max_raw"]:
            st["max_raw"] = raw_step

        mono = st["chunk_offset"] + raw_step if step_kind == "cycle" else raw_step
        if rtype in ("turn_summary", "cycle_summary"):
            st["closed_steps"].add(raw_step)
        return st["chunk_idx"], mono

    last_seen_sid = ""
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            explicit_sid = _extract_record_session_id(rec)
            if explicit_sid:
                last_seen_sid = explicit_sid
            sid = explicit_sid or last_seen_sid
            if sid in FORBIDDEN_HELDOUT_SESSIONS:
                out["heldout_records_skipped"] += 1
                out["heldout_sessions_seen"].add(sid)
                continue

            rtype = rec.get("type")
            has_turn = rec.get("turn") is not None
            has_cycle = rec.get("cycle") is not None
            step_kind = "turn" if has_turn else ("cycle" if has_cycle else "unknown")
            raw_step_val = rec.get("turn") if has_turn else (rec.get("cycle") if has_cycle else None)
            raw_step: int | None = None
            if raw_step_val is not None:
                try:
                    raw_step = int(raw_step_val)
                except (TypeError, ValueError):
                    raw_step = None

            chunk_idx = 0
            mono_step = raw_step
            if raw_step is not None and step_kind in ("turn", "cycle"):
                chunk_idx, mono_step = _assign_chunk_step(sid, step_kind, raw_step, str(rtype or ""))
                out["chunk_count_by_kind"][step_kind] = max(
                    out["chunk_count_by_kind"][step_kind], chunk_idx + 1
                )

            if rtype == "consultation":
                out["consultations"].append(
                    {
                        "record": rec,
                        "session_id": sid,
                        "step_kind": step_kind,
                        "chunk_idx": chunk_idx,
                        "raw_step": raw_step,
                        "mono_step": mono_step,
                    }
                )
            elif rtype in ("command", "order"):
                if raw_step is not None:
                    pairs = _parse_command_record(rec)
                    cmd_utc = _extract_command_utc(rec)
                    timed_pairs = [(act, ok, cmd_utc) for act, ok in pairs]
                    if sid:
                        out["commands_by_chunk_step"].setdefault((sid, chunk_idx, raw_step), []).extend(timed_pairs)
                    else:
                        out["commands_by_chunk_step_unscoped"].setdefault((chunk_idx, raw_step), []).extend(timed_pairs)
            elif rtype == "confirm_dialog":
                if raw_step is not None:
                    out["confirm_dialogs_by_chunk_step"][(chunk_idx, raw_step)] += 1
            elif rtype == "turn_summary":
                out["turn_summaries_count"] += 1
                if raw_step is not None and mono_step is not None:
                    out["turn_summaries_by_chunk_key"][(sid, chunk_idx, raw_step)] = rec
                    out["turn_summaries_by_chunk_key"][("", chunk_idx, raw_step)] = rec
                    out["turn_summary_steps"].add((sid, mono_step))
                for tid in rec.get("consult_task_ids") or []:
                    if isinstance(tid, str) and tid:
                        out["turn_summaries_by_task"][tid] = (rec, chunk_idx, raw_step, mono_step)
            elif rtype == "cycle_summary":
                out["cycle_summaries_count"] += 1
                if raw_step is not None and mono_step is not None:
                    out["cycle_summaries_by_chunk_key"][(sid, chunk_idx, raw_step)] = (rec, mono_step)
                    out["cycle_summaries_by_chunk_key"][("", chunk_idx, raw_step)] = (rec, mono_step)
                    out["cycle_summary_steps"].add((sid, mono_step))
                for tid in rec.get("consult_task_ids") or []:
                    if isinstance(tid, str) and tid:
                        out["cycle_summaries_by_task"][tid] = (rec, chunk_idx, raw_step, mono_step)

    return out


# ---------------------------------------------------------------------------
# Quality scoring, friendly-fire checks, and prompt/completion formatting
# ---------------------------------------------------------------------------


def _detect_friendly_fire(
    orders: list[dict[str, Any]],
    answer: str,
    snap_summary: dict[str, Any] | None,
) -> bool:
    if has_friendly_fire_violation_text(answer):
        return True
    own_ids: set[str] = (snap_summary or {}).get("own_unit_ids", set())
    non_hostile_ids: set[str] = (snap_summary or {}).get("non_hostile_contact_ids", set())
    for o in orders:
        ak = str(o.get("action_kind") or o.get("actionKind") or "").upper()
        title_body = f"{o.get('title', '')} {o.get('body', '')}"
        if has_friendly_fire_violation_text(title_body):
            return True
        if ak == "ATTACK_TARGET":
            tgt_obs = str(o.get("target_observation_id") or o.get("targetObservationId") or "").strip()
            if tgt_obs and (tgt_obs in own_ids or tgt_obs in non_hostile_ids):
                return True
    return False


def _score_trajectory(traj: dict[str, Any]) -> tuple[float, str]:
    """Compute transparent deterministic `(execution_reward, quality_tier)` in [0.0, 1.0]."""
    safety = traj["safety"]
    if safety["error_flag"] or safety["friendly_fire_flag"]:
        return 0.0, "rejected"

    mode = traj["mode"]
    answer = (traj.get("answer") or "").strip()
    orders = traj.get("orders") or []
    assessments = traj.get("assessments") or []
    if not answer and not orders and not assessments:
        return 0.0, "rejected"

    # Staff child completion ratio
    cstats = traj["child_stats"]
    staff_score = (
        cstats["succeeded"] / cstats["total"] if cstats["total"] > 0 else 1.0
    )

    # Effective execution score from command receipts or turn/cycle summary actions
    ex = traj["execution"]
    sum_actions = ex.get("summary_actions") or {}
    applied_by_action = ex.get("applied_by_action") or {}
    has_exec = ex["commands_total"] > 0 or bool(sum_actions)

    if has_exec:
        high_value_applied = sum(
            cnt for act, cnt in applied_by_action.items() if act in TACTICAL_HIGH_VALUE_COMMANDS
        )
        # Include structured summary actions if present
        summary_high_value = (
            int(sum_actions.get("attacks") or 0)
            + int(sum_actions.get("embarks") or 0)
            + int(sum_actions.get("resupplies") or 0)
            + int(sum_actions.get("recruits") or 0)
            + int(sum_actions.get("deploys") or 0)
            + int(sum_actions.get("evasion_maneuvers") or 0)
            + int(sum_actions.get("engagements") or 0)
        )
        summary_orders_issued = int(sum_actions.get("orders_issued") or 0)
        summary_orders_ok = int(sum_actions.get("orders_ok") or 0)
        if summary_orders_issued > 0:
            rate = min(1.0, summary_orders_ok / summary_orders_issued)
        elif ex["commands_total"] > 0:
            rate = ex["commands_applied"] / ex["commands_total"]
        else:
            rate = 0.5
        tactical_bonus = min(0.55, 0.15 * max(high_value_applied, summary_high_value))
        move_bonus = 0.15 if (applied_by_action.get("move_own_unit", 0) > 0 or int(sum_actions.get("moves") or 0) > 0) else 0.0
        if ex["commands_total"] > 0 and ex["commands_applied"] == 0 and summary_orders_ok == 0 and summary_high_value == 0:
            exec_score = 0.05
        else:
            exec_score = min(1.0, 0.35 * rate + tactical_bonus + move_bonus)
    else:
        exec_score = 0.50

    sit = traj["situation"]
    deltas = sit.get("deltas") or {}
    peacetime_warn = bool(sit.get("peacetime_warning"))
    progress_score = 0.50
    if isinstance(deltas.get("objectives_held_delta"), int):
        if deltas["objectives_held_delta"] > 0:
            progress_score += 0.30
        elif deltas["objectives_held_delta"] < 0:
            progress_score -= 0.25
    if isinstance(deltas.get("own_units_delta"), int):
        if deltas["own_units_delta"] > 0:
            progress_score += 0.15
        elif deltas["own_units_delta"] < 0:
            progress_score -= 0.20
    if peacetime_warn:
        progress_score -= 0.35
    progress_score = max(0.0, min(1.0, progress_score))

    if mode == "DRAFT_ORDERS":
        total_orders = len(orders)
        concrete = traj["concrete_order_count"]
        if total_orders == 0:
            actionability = 0.0
        else:
            concrete_ratio = concrete / total_orders
            grounded_targets = sum(
                1
                for o in orders
                if o.get("action_kind") in CONCRETE_ORDER_ACTIONS
                and o.get("target_unit_id")
                and (o.get("target_observation_id") or o.get("has_destination") or o.get("action_kind") in ("RESUPPLY_UNIT", "EMBARK_UNIT"))
            )
            grounded_bonus = min(0.30, 0.12 * grounded_targets)
            if concrete == 0:
                # Generic directive-only orders are valid but low-actionability.
                actionability = 0.18
            else:
                actionability = min(1.0, 0.45 + 0.35 * concrete_ratio + grounded_bonus)
        reward = (
            0.45 * actionability
            + 0.35 * exec_score
            + 0.10 * staff_score
            + 0.10 * progress_score
        )
        reward = round(max(0.0, min(1.0, reward)), 4)
        if reward >= 0.68 and concrete >= 1 and not peacetime_warn:
            tier = "gold"
        elif reward >= 0.44 and not peacetime_warn:
            tier = "silver"
        else:
            tier = "bronze"
        return reward, tier

    # BRIEFING mode
    n_ass = len(assessments)
    cited_entities = sum(len(a.get("entityIds") or a.get("entity_ids") or []) for a in assessments)
    has_uncertainty = any((a.get("uncertainty") or "").strip() for a in assessments)
    grounding = 0.20
    if n_ass > 0:
        grounding += 0.35
    if cited_entities > 0:
        grounding += min(0.30, 0.08 * cited_entities)
    if has_uncertainty:
        grounding += 0.15
    grounding = min(1.0, grounding)

    comp_tok = int(traj.get("completion_tokens") or 0)
    if comp_tok <= 0 or comp_tok <= 900:
        conciseness = 1.0
    elif comp_tok <= 1400:
        conciseness = 0.70
    else:
        conciseness = 0.40

    reward = (
        0.50 * grounding
        + 0.25 * exec_score
        + 0.15 * staff_score
        + 0.10 * conciseness
    )
    reward = round(max(0.0, min(1.0, reward)), 4)
    if reward >= 0.70 and n_ass >= 1 and cited_entities >= 1:
        tier = "gold"
    elif reward >= 0.45 and (n_ass >= 1 or len(answer) >= 80):
        tier = "silver"
    else:
        tier = "bronze"
    return reward, tier


def _trim_sentence(text: str, max_chars: int) -> str:
    """Deterministically tighten verbose prose to 1-2 crisp sentences within `max_chars`."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned or len(cleaned) <= max_chars:
        return cleaned
    # Keep first 1-2 sentences if they fit cleanly
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    acc = ""
    for sent in parts:
        cand = f"{acc} {sent}".strip() if acc else sent
        if len(cand) <= max_chars:
            acc = cand
        else:
            break
    if acc and len(acc) >= min(24, max_chars // 3):
        return acc
    # Word-boundary truncation fallback
    cut = cleaned[: max(1, max_chars - 1)]
    if " " in cut and len(cut) > 20:
        cut = cut.rsplit(" ", 1)[0]
    cut = cut.rstrip(" ,;:-")
    return f"{cut}." if cut and cut[-1] not in ".!?" else cut


def _wire_destination(dest: Any, action_kind: str) -> dict[str, Any] | None:
    if action_kind not in ("MOVE_UNIT", "ATTACK_TARGET") or not isinstance(dest, dict):
        return None
    if "x" in dest and "y" in dest:
        try:
            return {"x": int(dest["x"]), "y": int(dest["y"])}
        except Exception:
            return None
    if "latitude" in dest and "longitude" in dest:
        try:
            return {"latitude": float(dest["latitude"]), "longitude": float(dest["longitude"])}
        except Exception:
            return None
    return None


def format_wire_completion(traj: dict[str, Any], *, trim_concise: bool = False) -> str:
    """Format completion strictly matching Rust `order_drafts::validate` / `assessments::validate`."""
    ev_id = str(traj.get("evidence_id") or "").strip()
    if not ev_id:
        return format_assistant_completion(traj)

    mode = traj["mode"]
    if mode == "DRAFT_ORDERS":
        drafts = []
        for o in traj.get("orders") or []:
            ak = str(o.get("action_kind") or "DIRECTIVE").upper()
            uid = str(o.get("target_unit_id") or "").strip()
            obs_id = str(o.get("target_observation_id") or "").strip()
            prio = str(o.get("priority") or "NORMAL").upper()
            if prio not in ("LOW", "NORMAL", "HIGH", "URGENT"):
                prio = "NORMAL"
            title = str(o.get("title") or "").strip() or "Tactical directive"
            body = str(o.get("body") or "").strip() or title
            rationale = str(o.get("rationale") or "").strip()
            uncertainty = str(o.get("uncertainty") or "").strip()
            assumptions = [str(a).strip() for a in (o.get("assumptions") or []) if str(a).strip()]
            if trim_concise:
                title = _trim_sentence(title, 72) or "Tactical directive"
                body = _trim_sentence(body, 150) or title
                rationale = _trim_sentence(rationale, 110)
                uncertainty = _trim_sentence(uncertainty, 96)
                assumptions = [_trim_sentence(a, 85) for a in assumptions[:2]]
            else:
                title = title[:240]
                body = body[:4000]
                rationale = rationale[:1000]
                uncertainty = uncertainty[:500]
                assumptions = [a[:200] for a in assumptions[:3]]
            drafts.append(
                {
                    "action_kind": ak,
                    "target_unit_id": uid if uid else None,
                    "target_observation_id": obs_id if (ak == "ATTACK_TARGET" and obs_id) else None,
                    "destination": _wire_destination(o.get("destination"), ak),
                    "title": title,
                    "body": body,
                    "priority": prio,
                    "rationale": rationale,
                    "uncertainty": uncertainty,
                    "assumptions": assumptions,
                }
            )
        return json.dumps({"evidence_ids": [ev_id], "draft_orders": drafts}, ensure_ascii=False)

    if mode == "BRIEFING":
        items = []
        for a in traj.get("assessments") or []:
            topic = str(a.get("topic") or "COVERAGE_LIMIT")
            urgency = str(a.get("urgency") or "INFORMATIONAL").upper()
            if urgency not in ("INFORMATIONAL", "REVIEW"):
                urgency = "REVIEW"
            eids = [str(x) for x in (a.get("entityIds") or a.get("entity_ids") or []) if str(x).strip()][:20]
            text = str(a.get("text") or "").strip()
            uncertainty = str(a.get("uncertainty") or "").strip()
            assumptions = [str(x).strip() for x in (a.get("assumptions") or []) if str(x).strip()]
            if trim_concise:
                text = _trim_sentence(text, 170)
                uncertainty = _trim_sentence(uncertainty, 110)
                assumptions = [_trim_sentence(x, 85) for x in assumptions[:2]]
            else:
                text = text[:500]
                uncertainty = uncertainty[:300]
                assumptions = [x[:200] for x in assumptions[:3]]
            item: dict[str, Any] = {
                "kind": "OBSERVATION_SUMMARY",
                "topic": topic,
                "entity_ids": eids,
                "urgency": urgency,
                "evidence_ids": [ev_id],
            }
            if a.get("decisionProposal"):
                item["decision_proposal"] = a["decisionProposal"]
                if text or uncertainty or assumptions:
                    item["text"] = text or "See evidence."
                    item["uncertainty"] = uncertainty or "Coverage limited."
                    item["assumptions"] = assumptions
            else:
                item["text"] = text or "Reported evidence summary."
                item["uncertainty"] = uncertainty or "Unverified outside pinned snapshot."
                item["assumptions"] = assumptions
            items.append(item)
        return json.dumps({"evidence_ids": [ev_id], "assessments": items}, ensure_ascii=False)

    return format_assistant_completion(traj)


def relabel_zero_thinking_effort(row: dict[str, Any]) -> dict[str, Any]:
    """Enforce Option-A2 parity: rows with zero `reasoning_content` must be labeled `none`."""
    out = dict(row)
    if "messages" in out:
        msgs = out.get("messages") or []
        last = msgs[-1] if msgs else {}
        has_rc = bool(str(last.get("reasoning_content") or "").strip())
        if not has_rc:
            out["reasoning_effort"] = "none"
    elif "chosen" in out and "rejected" in out:
        ch_rc = bool(str((out.get("chosen") or {}).get("reasoning_content") or "").strip())
        rej_rc = bool(str((out.get("rejected") or {}).get("reasoning_content") or "").strip())
        if not ch_rc and not rej_rc:
            out["reasoning_effort"] = "none"
    return out


def format_assistant_completion(traj: dict[str, Any]) -> str:
    """Build structured JSON completion aligned with harness / build_pilot_dataset.py schemas."""
    mode = traj["mode"]
    if mode == "DRAFT_ORDERS" and traj.get("orders"):
        drafts = []
        for o in traj["orders"]:
            item: dict[str, Any] = {
                "title": o.get("title", ""),
                "body": o.get("body", ""),
                "action_kind": o.get("action_kind", "DIRECTIVE"),
                "target_unit_id": o.get("target_unit_id", ""),
                "target_unit_label": o.get("target_unit_label", ""),
                "target_observation_id": o.get("target_observation_id", ""),
            }
            if o.get("destination"):
                item["destination"] = o["destination"]
            if o.get("rationale"):
                item["rationale"] = o["rationale"]
            if o.get("uncertainty"):
                item["uncertainty"] = o["uncertainty"]
            drafts.append(item)
        return json.dumps({"draft_orders": drafts}, ensure_ascii=False)

    if mode == "BRIEFING" and traj.get("assessments"):
        items = []
        for a in traj["assessments"]:
            item = {
                "topic": a.get("topic", "COVERAGE_LIMIT"),
                "urgency": a.get("urgency", "INFORMATIONAL"),
                "entity_ids": list(a.get("entityIds") or a.get("entity_ids") or []),
                "text": a.get("text", ""),
                "uncertainty": a.get("uncertainty", ""),
            }
            if a.get("decisionProposal"):
                item["decision_proposal"] = a["decisionProposal"]
            items.append(item)
        return json.dumps({"assessments": items}, ensure_ascii=False)

    return (traj.get("answer") or "").strip()


def reconstruct_prompt_messages(
    traj: dict[str, Any],
    snap_summary: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Build deterministic chat system + user messages when `dataset-tool` is not invoked."""
    game = traj["game"]
    role = traj["role"]
    mode = traj["mode"]
    if mode == "DRAFT_ORDERS":
        sys_msg = (
            f"You are the {role} staff assistant for a {game} wargaming command harness. "
            "Draft bounded, evidence-grounded tactical orders strictly from supplied observations "
            "and standing orders. Never invent unit IDs, contact IDs, coordinates, or unconfirmed "
            "combat outcomes, and never target allied or neutral contacts. Return valid JSON with "
            "top-level key `draft_orders`."
        )
    else:
        sys_msg = (
            f"You are the {role} staff assistant for a {game} wargaming command harness. "
            "Synthesize situation briefings strictly from supplied observations, preserving Fog of War "
            "and reporting uncertainty explicitly without inventing unconfirmed unit states. Return "
            "valid JSON with top-level key `assessments`."
        )

    sit = traj["situation"]
    user_payload: dict[str, Any] = {
        "game": game,
        "role": role,
        "mode": mode,
        "session_id": traj["session_id"],
        "evidence_id": traj.get("evidence_id") or "",
        "revision": traj.get("revision") or 0,
        "turn_or_cycle": traj.get("turn_or_cycle"),
        "sim_time": traj.get("sim_time") or "",
        "question": traj.get("question") or f"Provide {mode.lower()} assessment from supplied evidence.",
        "standing_orders": traj.get("standing_orders") or "",
        "observation_counts": {
            "included": traj.get("included_observations", 0),
            "omitted": traj.get("omitted_observations", 0),
            "own_units": sit.get("own_units"),
            "contacts": sit.get("contacts"),
            "hostile_contacts": sit.get("hostile_contacts"),
        },
    }
    if snap_summary:
        user_payload["own_units_sample"] = snap_summary.get("own_units_preview", [])[:12]
        user_payload["contacts_sample"] = snap_summary.get("contacts_preview", [])[:12]
    if traj.get("children"):
        user_payload["staff_consultations"] = [
            {
                "role": c.get("role"),
                "state": c.get("state"),
                "assessments": c.get("assessments", [])[:4],
            }
            for c in traj["children"]
        ]

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def export_prompts_via_dataset_tool(
    dataset_tool: Path,
    routing_cfg: Path,
    db_path: Path,
    trajs: list[dict[str, Any]],
    *,
    return_full: bool = False,
) -> dict[str, Any]:
    """Invoke `dataset-tool export-prompt` for trajectories with valid SQLite perspectives.

    Returns `{record_id: (system_with_addon, user_prompt)}` when `return_full=False`, or
    `{record_id: full_export_dict}` when `return_full=True`.
    """
    if not dataset_tool.is_file() or not db_path.is_file():
        return {}

    reqs: list[dict[str, Any]] = []
    rec_ids: list[str] = []
    for traj in trajs:
        sid = traj.get("session_id") or ""
        ep = traj.get("epoch") or ""
        obs = traj.get("observer_id") or ""
        rev = int(traj.get("revision") or 0)
        if not (sid and ep and obs and rev > 0) or sid in FORBIDDEN_HELDOUT_SESSIONS:
            continue
        role_arg = ROLE_SHORT_FOR_TOOL.get(traj.get("role", "XO"), "xo")
        mode_arg = "draft_orders" if traj.get("mode") == "DRAFT_ORDERS" else "briefing"
        req: dict[str, Any] = {
            "db": str(db_path),
            "session_id": sid,
            "epoch": ep,
            "observer_id": obs,
            "revision": rev,
            "role": role_arg,
            "mode": mode_arg,
            "question": traj.get("question") or "Summarize the current situation strictly from supplied evidence.",
            "standing_orders": traj.get("standing_orders") or "",
            "model": traj.get("model") or "inkling-2-mini",
        }
        if routing_cfg.is_file():
            req["routing_config"] = str(routing_cfg)
        reqs.append(req)
        rec_ids.append(traj["record_id"])

    if not reqs:
        return {}

    exported: dict[str, Any] = {}
    batch_size = 80
    for start in range(0, len(reqs), batch_size):
        batch_reqs = reqs[start : start + batch_size]
        batch_ids = rec_ids[start : start + batch_size]
        payload = "\n".join(json.dumps(r) for r in batch_reqs) + "\n"
        try:
            res = subprocess.run(
                [str(dataset_tool), "export-prompt"],
                input=payload,
                text=True,
                capture_output=True,
                cwd=str(REPO_ROOT),
                check=True,
                timeout=120,
            )
        except Exception:
            continue

        lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
        if len(lines) != len(batch_ids):
            continue

        for rid, ln in zip(batch_ids, lines):
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and not obj.get("error") and obj.get("system_with_addon") and obj.get("user"):
                exported[rid] = obj if return_full else (str(obj["system_with_addon"]), str(obj["user"]))
    return exported


def validate_completions_via_dataset_tool(
    dataset_tool: Path,
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Batch-invoke `dataset-tool validate-completion` and return parsed results."""
    if not items or not dataset_tool.is_file():
        return []
    results: list[dict[str, Any]] = []
    batch_size = 80
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        payload = "\n".join(json.dumps(it, ensure_ascii=False) for it in batch) + "\n"
        try:
            res = subprocess.run(
                [str(dataset_tool), "validate-completion"],
                input=payload,
                text=True,
                capture_output=True,
                cwd=str(REPO_ROOT),
                check=True,
                timeout=120,
            )
            lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
            if len(lines) != len(batch):
                results.extend({"valid": False, "error": "validate_line_count_mismatch"} for _ in batch)
                continue
            for ln in lines:
                try:
                    results.append(json.loads(ln))
                except json.JSONDecodeError:
                    results.append({"valid": False, "error": "validate_invalid_json"})
        except Exception as exc:
            results.extend({"valid": False, "error": f"validate_exec_error:{exc}"} for _ in batch)
    return results


# ---------------------------------------------------------------------------
# Run ingestion
# ---------------------------------------------------------------------------


def _canonical_content_hash(traj: dict[str, Any]) -> str:
    h = hashlib.sha256()
    parts = [
        str(traj.get("game", "")),
        str(traj.get("session_id", "")),
        str(traj.get("task_id", "")),
        str(traj.get("mode", "")),
        str(traj.get("answer", "")),
        json.dumps(traj.get("orders", []), sort_keys=True),
        json.dumps(traj.get("assessments", []), sort_keys=True),
    ]
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:24]


def _normalize_orders(
    raw_orders: list[dict[str, Any]],
    sqlite_orders_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    seen_ids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for ro in raw_orders:
        oid = str(ro.get("orderId") or ro.get("order_id") or "")
        if oid and oid in seen_ids:
            continue
        if oid:
            seen_ids.add(oid)
        sq = sqlite_orders_by_id.get(oid, {})
        ak = str(ro.get("actionKind") or ro.get("action_kind") or sq.get("actionKind") or "DIRECTIVE")
        dest = ro.get("destination") or sq.get("destination")
        normalized.append(
            {
                "order_id": oid,
                "title": str(ro.get("title") or sq.get("title") or ""),
                "body": str(ro.get("body") or sq.get("body") or ""),
                "action_kind": ak,
                "role": str(ro.get("role") or sq.get("role") or "XO"),
                "status": str(ro.get("status") or sq.get("status") or "DRAFT"),
                "priority": str(ro.get("priority") or sq.get("priority") or "NORMAL"),
                "target_unit_id": str(ro.get("targetUnitId") or ro.get("target_unit_id") or sq.get("targetUnitId") or ""),
                "target_unit_label": str(ro.get("targetUnitLabel") or ro.get("target_unit_label") or sq.get("targetUnitLabel") or ""),
                "target_observation_id": str(ro.get("targetObservationId") or ro.get("target_observation_id") or sq.get("targetObservationId") or ""),
                "has_destination": bool(ro.get("hasDestination") or sq.get("hasDestination") or dest is not None),
                "destination": dest,
                "rationale": str(ro.get("rationale") or sq.get("rationale") or ""),
                "uncertainty": str(ro.get("uncertainty") or sq.get("uncertainty") or ""),
                "assumptions": list(ro.get("assumptions") or sq.get("assumptions") or []),
            }
        )
    return normalized


def ingest_run(
    run_dir: Path,
    summary_path: Path | None,
    *,
    export_prompts: bool = False,
    dataset_tool: Path = DEFAULT_DATASET_TOOL,
    routing_cfg: Path = DEFAULT_ROUTING_CFG,
    scrub_counter: dict[str, int] | None = None,
    include_child_tasks: bool = False,
    trim_concise_json: bool = False,
    relabel_zero_thinking: bool = False,
) -> dict[str, Any]:
    """Ingest a single run directory into trajectory dicts, prompt maps, and run metadata."""
    db_path = run_dir / "evidence.sqlite"
    log_path = run_dir / "decision-log.jsonl"

    sq = load_sqlite_data(db_path)
    dl = load_decision_log(log_path)

    heldout_sessions_seen: set[str] = set(dl["heldout_sessions_seen"])
    heldout_records_skipped = int(dl["heldout_records_skipped"])
    for sid in sq["all_sessions"]:
        if sid in FORBIDDEN_HELDOUT_SESSIONS:
            heldout_sessions_seen.add(sid)
            heldout_records_skipped += 1

    # Infer primary game for this run directory to pick the right summary section
    sample_sid = next((s for s in sorted(sq["all_sessions"]) if s not in FORBIDDEN_HELDOUT_SESSIONS), "")
    sample_gid = sq["session_game_ids"].get(sample_sid, "")
    dl_explicit_game = ""
    if dl["consultations"]:
        c0 = dl["consultations"][0]
        rec0 = c0["record"]
        dl_explicit_game = str(rec0.get("game") or "")
        if not sample_sid:
            sample_sid = str(c0.get("session_id") or "")
        if not dl_explicit_game:
            if c0.get("step_kind") == "cycle":
                dl_explicit_game = "sea_power"
            elif c0.get("step_kind") == "turn":
                dl_explicit_game = "hex_of_steel"
    if not dl_explicit_game:
        if dl["cycle_summaries_count"] > 0:
            dl_explicit_game = "sea_power"
        elif dl["turn_summaries_count"] > 0:
            dl_explicit_game = "hex_of_steel"
    game_hint = infer_game(
        explicit_game=dl_explicit_game,
        game_id=sample_gid,
        session_id=sample_sid,
        run_dir=run_dir,
    )
    summary_data = resolve_summary_data(run_dir, summary_path, game_hint)
    run_outcome = str(summary_data.get("outcome") or "")
    run_outcome_tag = classify_outcome_tag(run_outcome)

    trajectories: list[dict[str, Any]] = []
    snap_for_record: dict[str, dict[str, Any] | None] = {}
    seen_task_keys: set[tuple[str, str]] = set()

    # 1. Process consultations from decision-log.jsonl first (richer wall_ms / turn / cycle context)
    for c_entry in dl["consultations"]:
        rec = c_entry["record"]
        task = rec.get("task") or {}
        if not isinstance(task, dict):
            continue
        tid = str(task.get("taskId") or task.get("task_id") or "")
        sid = str(rec.get("session_id") or c_entry.get("session_id") or "")
        sq_task = sq["tasks_by_id"].get(tid, {})
        if not sid:
            sid = str(sq_task.get("sessionId") or "")
        if sid in FORBIDDEN_HELDOUT_SESSIONS:
            heldout_sessions_seen.add(sid)
            heldout_records_skipped += 1
            continue
        if not tid or not sid:
            continue

        seen_task_keys.add((sid, tid))
        ep = str(sq_task.get("epoch") or "")
        obs = str(sq_task.get("observerId") or summary_data.get("observer_id") or "")
        rev = int(task.get("revision") or rec.get("revision") or sq_task.get("revision") or 0)
        snap = sq["snapshots_by_key"].get((sid, ep, obs, rev))

        # Chunk-aware & consult_task_ids-authoritative turn_summary / cycle_summary lookup
        chunk_idx: int = int(c_entry.get("chunk_idx") or 0)
        raw_step: int | None = c_entry.get("raw_step")
        step_int: int | None = c_entry.get("mono_step")
        step_kind: str = str(c_entry.get("step_kind") or "unknown")

        tsum: dict[str, Any] | None = None
        csum: dict[str, Any] | None = None

        tsum_hit = dl["turn_summaries_by_task"].get(tid)
        if tsum_hit is not None:
            tsum, ts_chunk, ts_raw, ts_mono = tsum_hit
            chunk_idx = ts_chunk
            if ts_raw is not None:
                raw_step = ts_raw
            if ts_mono is not None:
                step_int = ts_mono
            step_kind = "turn"

        csum_hit = dl["cycle_summaries_by_task"].get(tid)
        if csum_hit is not None:
            csum, cs_chunk, cs_raw, cs_mono = csum_hit
            chunk_idx = cs_chunk
            if cs_raw is not None:
                raw_step = cs_raw
            if cs_mono is not None:
                step_int = cs_mono
            step_kind = "cycle"

        if tsum is None and step_kind == "turn" and raw_step is not None:
            tsum = (
                dl["turn_summaries_by_chunk_key"].get((sid, chunk_idx, raw_step))
                or dl["turn_summaries_by_chunk_key"].get(("", chunk_idx, raw_step))
            )
        if csum is None and step_kind == "cycle" and raw_step is not None:
            cs_pair = (
                dl["cycle_summaries_by_chunk_key"].get((sid, chunk_idx, raw_step))
                or dl["cycle_summaries_by_chunk_key"].get(("", chunk_idx, raw_step))
            )
            if cs_pair is not None:
                csum, cs_mono = cs_pair
                step_int = cs_mono

        game = infer_game(
            explicit_game=(tsum or {}).get("game") or (csum or {}).get("game") or rec.get("game"),
            game_id=(snap or {}).get("game_id") or sq["session_game_ids"].get(sid),
            session_id=sid,
            observer_id=obs,
            run_dir=run_dir,
        )
        if step_kind == "unknown":
            step_kind = "turn" if game == "hex_of_steel" else ("cycle" if game == "sea_power" else "unknown")

        raw_orders = task.get("fullOrders") or task.get("draftedOrders") or sq_task.get("draftedOrders") or []
        orders = _normalize_orders(raw_orders, sq["orders_by_id"])
        order_kind_counts = Counter(o["action_kind"] for o in orders)
        concrete_cnt = sum(cnt for ak, cnt in order_kind_counts.items() if ak in CONCRETE_ORDER_ACTIONS)
        directive_cnt = order_kind_counts.get("DIRECTIVE", 0)

        # Build children list
        raw_children = task.get("children") or []
        children: list[dict[str, Any]] = []
        if raw_children:
            for c in raw_children:
                if not isinstance(c, dict):
                    continue
                c_ass = c.get("assessments") or []
                children.append(
                    {
                        "task_id": str(c.get("taskId") or ""),
                        "role": str(c.get("role") or "UNSPECIFIED"),
                        "model": str(c.get("model") or ""),
                        "provider": str(c.get("provider") or ""),
                        "thinking_effort": str(c.get("thinkingEffort") or ""),
                        "state": str(c.get("state") or "UNSPECIFIED"),
                        "elapsed_ms": int(c.get("elapsedMs") or 0),
                        "prompt_tokens": int(c.get("promptTokens") or 0),
                        "completion_tokens": int(c.get("completionTokens") or 0),
                        "error": str(c.get("error") or ""),
                        "assessments_count": len(c_ass),
                        "assessments": c_ass,
                    }
                )
        else:
            for cid in sq_task.get("childTaskIds") or []:
                ct = sq["tasks_by_id"].get(cid)
                if ct:
                    c_ass = ct.get("assessments") or []
                    children.append(
                        {
                            "task_id": cid,
                            "role": ct.get("role", "UNSPECIFIED"),
                            "model": ct.get("model", ""),
                            "provider": ct.get("provider", ""),
                            "thinking_effort": ct.get("thinkingEffort", ""),
                            "state": ct.get("state", "UNSPECIFIED"),
                            "elapsed_ms": int(ct.get("elapsedMs") or 0),
                            "prompt_tokens": int(ct.get("promptTokens") or 0),
                            "completion_tokens": int(ct.get("completionTokens") or 0),
                            "error": ct.get("error", ""),
                            "assessments_count": len(c_ass),
                            "assessments": c_ass,
                        }
                    )

        child_stats = {
            "total": len(children),
            "succeeded": sum(1 for c in children if c["state"] == "SUCCEEDED"),
            "failed": sum(1 for c in children if c["state"] != "SUCCEEDED"),
            "total_elapsed_ms": sum(c["elapsed_ms"] for c in children),
            "total_prompt_tokens": sum(c["prompt_tokens"] for c in children),
            "total_completion_tokens": sum(c["completion_tokens"] for c in children),
        }

        # Execution telemetry strictly scoped to (session_id, chunk_idx, raw_step) + time window
        raw_step_cmds: list[tuple[str, bool, str]] = []
        if raw_step is not None:
            raw_step_cmds = list(dl["commands_by_chunk_step"].get((sid, chunk_idx, raw_step), [])) + list(
                dl["commands_by_chunk_step_unscoped"].get((chunk_idx, raw_step), [])
            )
        summary_utc = str((csum or tsum or {}).get("utc") or "")
        consult_utc_start = str(rec.get("utc_start") or "")
        consult_utc_end = str(rec.get("utc_end") or "")
        step_cmds = _filter_commands_for_window(
            raw_step_cmds,
            consult_utc_start=consult_utc_start,
            consult_utc_end=consult_utc_end,
            summary_utc=summary_utc,
        )
        applied_by_action: Counter[str] = Counter()
        rejected_by_action: Counter[str] = Counter()
        for act, is_ok in step_cmds:
            if is_ok:
                applied_by_action[act] += 1
            else:
                rejected_by_action[act] += 1
        cmds_applied = sum(applied_by_action.values())
        cmds_rejected = sum(rejected_by_action.values())
        cmds_total = cmds_applied + cmds_rejected

        sum_actions: dict[str, Any] = {}
        telemetry_source = "decision_log_commands" if cmds_total > 0 else "sqlite_only"
        if tsum is not None:
            telemetry_source = "turn_summary"
            if isinstance(tsum.get("actions"), dict):
                sum_actions = dict(tsum["actions"])
        elif csum is not None:
            telemetry_source = "cycle_summary"
            if isinstance(csum.get("actions"), dict):
                sum_actions = dict(csum["actions"])

        # If cycle_summary provides orders_issued/orders_ok and step_cmds was empty, reflect in totals
        if cmds_total == 0 and isinstance(sum_actions.get("orders_issued"), int):
            oi = int(sum_actions["orders_issued"])
            oo = int(sum_actions.get("orders_ok") or 0)
            cmds_total = oi
            cmds_applied = min(oi, oo)
            cmds_rejected = max(0, oi - cmds_applied)

        apply_rate = round(cmds_applied / cmds_total, 4) if cmds_total > 0 else None

        own_units_val = (
            tsum.get("own_units") if tsum and tsum.get("own_units") is not None else
            csum.get("own_units") if csum and csum.get("own_units") is not None else
            rec.get("own_units") if rec.get("own_units") is not None else
            (snap or {}).get("own_units_count")
        )
        contacts_val = (
            tsum.get("contacts") if tsum and tsum.get("contacts") is not None else
            csum.get("contacts") if csum and csum.get("contacts") is not None else
            rec.get("contacts") if rec.get("contacts") is not None else
            (snap or {}).get("contacts_count")
        )
        hostile_val = (
            tsum.get("hostile_contacts") if tsum and tsum.get("hostile_contacts") is not None else
            csum.get("hostile_contacts") if csum and csum.get("hostile_contacts") is not None else
            (snap or {}).get("hostile_contacts_count")
        )

        standing_orders_txt = sq_task.get("standingOrders") or sq["standing_orders_by_persp"].get((sid, ep, obs), "")
        question_txt = sq_task.get("question") or ""
        answer_txt = str(task.get("answer") or sq_task.get("answer") or "")
        assessments = task.get("assessments") or sq_task.get("assessments") or []
        state = str(task.get("state") or sq_task.get("state") or "UNSPECIFIED")
        err_txt = str(task.get("error") or sq_task.get("error") or "")
        peacetime_warn = tsum.get("peacetime_warning") if tsum is not None else None

        traj: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "record_id": f"{sid}:{tid}",
            "game": game,
            "run_dir": str(run_dir),
            "run_outcome": run_outcome,
            "run_outcome_tag": run_outcome_tag,
            "session_id": sid,
            "epoch": ep,
            "observer_id": obs,
            "task_id": tid,
            "evidence_id": str(sq_task.get("evidenceId") or (snap or {}).get("evidence_id") or ""),
            "turn_or_cycle": step_int,
            "turn_or_cycle_kind": step_kind,
            "chunk_index": chunk_idx,
            "chunk_local_step": raw_step,
            "revision": rev,
            "utc_start": str(rec.get("utc_start") or sq_task.get("createdAt") or ""),
            "utc_end": str(rec.get("utc_end") or sq_task.get("updatedAt") or ""),
            "sim_time": str(rec.get("sim_time") or (snap or {}).get("sim_time") or ""),
            "role": str(task.get("role") or sq_task.get("role") or "XO"),
            "mode": str(task.get("mode") or sq_task.get("mode") or "BRIEFING"),
            "state": state,
            "model": str(task.get("model") or sq_task.get("model") or ""),
            "provider": str(task.get("provider") or sq_task.get("provider") or ""),
            "thinking_effort": str(task.get("thinkingEffort") or sq_task.get("thinkingEffort") or ""),
            "question": question_txt,
            "standing_orders": standing_orders_txt,
            "included_observations": int(task.get("includedObservations") or sq_task.get("includedObservations") or 0),
            "omitted_observations": int(task.get("omittedObservations") or sq_task.get("omittedObservations") or 0),
            "wall_ms": int(rec.get("wall_ms") or task.get("elapsedMs") or sq_task.get("elapsedMs") or 0),
            "elapsed_ms": int(task.get("elapsedMs") or sq_task.get("elapsedMs") or 0),
            "prompt_tokens": int(task.get("promptTokens") or sq_task.get("promptTokens") or 0),
            "completion_tokens": int(task.get("completionTokens") or sq_task.get("completionTokens") or 0),
            "error": err_txt,
            "answer": answer_txt,
            "assessments": assessments,
            "orders": orders,
            "order_action_kind_counts": dict(sorted(order_kind_counts.items())),
            "concrete_order_count": concrete_cnt,
            "directive_order_count": directive_cnt,
            "children": children,
            "child_stats": child_stats,
            "situation": {
                "own_units": own_units_val,
                "contacts": contacts_val,
                "hostile_contacts": hostile_val,
                "island_units": tsum.get("island_units") if tsum else None,
                "mainland_sea_units": tsum.get("mainland_sea_units") if tsum else None,
                "objectives_held": tsum.get("objectives_held") if tsum else None,
                "money": tsum.get("money") if tsum else None,
                "manpower": tsum.get("manpower") if tsum else None,
                "torpedo_alerts": csum.get("torpedo_alerts") if csum else None,
                "peacetime_warning": peacetime_warn,
                "deltas": {
                    "own_units_delta": None,
                    "contacts_delta": None,
                    "hostile_contacts_delta": None,
                    "objectives_held_delta": None,
                },
            },
            "telemetry_source": telemetry_source,
            "execution": {
                "commands_total": cmds_total,
                "commands_applied": cmds_applied,
                "commands_rejected": cmds_rejected,
                "apply_rate": apply_rate,
                "applied_by_action": dict(sorted(applied_by_action.items())),
                "rejected_by_action": dict(sorted(rejected_by_action.items())),
                "summary_actions": sum_actions,
                "confirm_dialogs": int(dl["confirm_dialogs_by_chunk_step"].get((chunk_idx, raw_step), 0))
                if raw_step is not None
                else 0,
            },
            "safety": {
                "friendly_fire_flag": _detect_friendly_fire(orders, answer_txt, snap),
                "error_flag": (state != "SUCCEEDED") or bool(err_txt.strip()),
            },
        }
        trajectories.append(traj)
        snap_for_record[traj["record_id"]] = snap

    # 2. Recover any root tasks present only in evidence.sqlite (e.g. runs without decision-log.jsonl)
    for tid, sq_task in sorted(sq["tasks_by_id"].items(), key=lambda kv: (kv[1].get("createdAt", ""), kv[0])):
        sid = str(sq_task.get("sessionId") or "")
        if not sid or sid in FORBIDDEN_HELDOUT_SESSIONS:
            continue
        if (sid, tid) in seen_task_keys:
            continue
        # Only root tasks (skip internal child tasks that belong to a parent XO task)
        if sq_task.get("parentTaskId"):
            continue

        ep = str(sq_task.get("epoch") or "")
        obs = str(sq_task.get("observerId") or "")
        rev = int(sq_task.get("revision") or 0)
        snap = sq["snapshots_by_key"].get((sid, ep, obs, rev))
        game = infer_game(
            game_id=(snap or {}).get("game_id") or sq["session_game_ids"].get(sid),
            session_id=sid,
            observer_id=obs,
            run_dir=run_dir,
        )
        turn_val = (snap or {}).get("turn")
        step_int = int(turn_val) if isinstance(turn_val, int) and turn_val > 0 else None
        step_kind = "turn" if game == "hex_of_steel" else ("cycle" if game == "sea_power" else "unknown")

        raw_orders = sq_task.get("draftedOrders") or sq["orders_by_task"].get(tid, [])
        orders = _normalize_orders(raw_orders, sq["orders_by_id"])
        order_kind_counts = Counter(o["action_kind"] for o in orders)
        concrete_cnt = sum(cnt for ak, cnt in order_kind_counts.items() if ak in CONCRETE_ORDER_ACTIONS)
        directive_cnt = order_kind_counts.get("DIRECTIVE", 0)

        children = []
        for cid in sq_task.get("childTaskIds") or []:
            ct = sq["tasks_by_id"].get(cid)
            if ct:
                c_ass = ct.get("assessments") or []
                children.append(
                    {
                        "task_id": cid,
                        "role": ct.get("role", "UNSPECIFIED"),
                        "model": ct.get("model", ""),
                        "provider": ct.get("provider", ""),
                        "thinking_effort": ct.get("thinkingEffort", ""),
                        "state": ct.get("state", "UNSPECIFIED"),
                        "elapsed_ms": int(ct.get("elapsedMs") or 0),
                        "prompt_tokens": int(ct.get("promptTokens") or 0),
                        "completion_tokens": int(ct.get("completionTokens") or 0),
                        "error": ct.get("error", ""),
                        "assessments_count": len(c_ass),
                        "assessments": c_ass,
                    }
                )

        child_stats = {
            "total": len(children),
            "succeeded": sum(1 for c in children if c["state"] == "SUCCEEDED"),
            "failed": sum(1 for c in children if c["state"] != "SUCCEEDED"),
            "total_elapsed_ms": sum(c["elapsed_ms"] for c in children),
            "total_prompt_tokens": sum(c["prompt_tokens"] for c in children),
            "total_completion_tokens": sum(c["completion_tokens"] for c in children),
        }

        answer_txt = str(sq_task.get("answer") or "")
        state = str(sq_task.get("state") or "UNSPECIFIED")
        err_txt = str(sq_task.get("error") or "")
        standing_orders_txt = sq_task.get("standingOrders") or sq["standing_orders_by_persp"].get((sid, ep, obs), "")

        traj = {
            "schema_version": SCHEMA_VERSION,
            "record_id": f"{sid}:{tid}",
            "game": game,
            "run_dir": str(run_dir),
            "run_outcome": run_outcome,
            "run_outcome_tag": run_outcome_tag,
            "session_id": sid,
            "epoch": ep,
            "observer_id": obs,
            "task_id": tid,
            "evidence_id": str(sq_task.get("evidenceId") or (snap or {}).get("evidence_id") or ""),
            "turn_or_cycle": step_int,
            "turn_or_cycle_kind": step_kind,
            "chunk_index": 0,
            "chunk_local_step": step_int,
            "revision": rev,
            "utc_start": str(sq_task.get("createdAt") or ""),
            "utc_end": str(sq_task.get("updatedAt") or ""),
            "sim_time": str((snap or {}).get("sim_time") or ""),
            "role": str(sq_task.get("role") or "XO"),
            "mode": str(sq_task.get("mode") or "BRIEFING"),
            "state": state,
            "model": str(sq_task.get("model") or ""),
            "provider": str(sq_task.get("provider") or ""),
            "thinking_effort": str(sq_task.get("thinkingEffort") or ""),
            "question": str(sq_task.get("question") or ""),
            "standing_orders": standing_orders_txt,
            "included_observations": int(sq_task.get("includedObservations") or 0),
            "omitted_observations": int(sq_task.get("omittedObservations") or 0),
            "wall_ms": int(sq_task.get("elapsedMs") or 0),
            "elapsed_ms": int(sq_task.get("elapsedMs") or 0),
            "prompt_tokens": int(sq_task.get("promptTokens") or 0),
            "completion_tokens": int(sq_task.get("completionTokens") or 0),
            "error": err_txt,
            "answer": answer_txt,
            "assessments": sq_task.get("assessments") or [],
            "orders": orders,
            "order_action_kind_counts": dict(sorted(order_kind_counts.items())),
            "concrete_order_count": concrete_cnt,
            "directive_order_count": directive_cnt,
            "children": children,
            "child_stats": child_stats,
            "situation": {
                "own_units": (snap or {}).get("own_units_count"),
                "contacts": (snap or {}).get("contacts_count"),
                "hostile_contacts": (snap or {}).get("hostile_contacts_count"),
                "island_units": None,
                "mainland_sea_units": None,
                "objectives_held": None,
                "money": None,
                "manpower": None,
                "torpedo_alerts": None,
                "peacetime_warning": None,
                "deltas": {
                    "own_units_delta": None,
                    "contacts_delta": None,
                    "hostile_contacts_delta": None,
                    "objectives_held_delta": None,
                },
            },
            "telemetry_source": "sqlite_only",
            "execution": {
                "commands_total": 0,
                "commands_applied": 0,
                "commands_rejected": 0,
                "apply_rate": None,
                "applied_by_action": {},
                "rejected_by_action": {},
                "summary_actions": {},
                "confirm_dialogs": 0,
            },
            "safety": {
                "friendly_fire_flag": _detect_friendly_fire(orders, answer_txt, snap),
                "error_flag": (state != "SUCCEEDED") or bool(err_txt.strip()),
            },
        }
        trajectories.append(traj)
        snap_for_record[traj["record_id"]] = snap

    # 3. Compute within-session turn/cycle deltas in chronological order
    by_session: dict[str, list[dict[str, Any]]] = {}
    for traj in trajectories:
        by_session.setdefault(traj["session_id"], []).append(traj)
    for sid, items in by_session.items():
        items.sort(
            key=lambda t: (
                t.get("chunk_index") or 0,
                t.get("turn_or_cycle") or 0,
                t.get("revision") or 0,
                t.get("utc_start") or "",
            )
        )
        prev_sit: dict[str, Any] | None = None
        for traj in items:
            cur_sit = traj["situation"]
            if prev_sit is not None:
                for field, dkey in (
                    ("own_units", "own_units_delta"),
                    ("contacts", "contacts_delta"),
                    ("hostile_contacts", "hostile_contacts_delta"),
                    ("objectives_held", "objectives_held_delta"),
                ):
                    if isinstance(cur_sit.get(field), int) and isinstance(prev_sit.get(field), int):
                        cur_sit["deltas"][dkey] = cur_sit[field] - prev_sit[field]
            prev_sit = cur_sit

    # 4. Score trajectories, attach hashes, and scrub secrets
    for traj in trajectories:
        reward, tier = _score_trajectory(traj)
        traj["execution_reward"] = reward
        traj["quality_tier"] = tier
        traj["content_hash"] = _canonical_content_hash(traj)

    trajectories = [scrub_obj(t, scrub_counter) for t in trajectories]

    # 5. Optional child G2/G3/G4 trajectory extraction (`--include-child-tasks`)
    child_trajectories: list[dict[str, Any]] = []
    if include_child_tasks:
        parent_by_tid: dict[str, dict[str, Any]] = {t["task_id"]: t for t in trajectories}
        for tid, sq_task in sorted(sq["tasks_by_id"].items(), key=lambda kv: (kv[1].get("createdAt", ""), kv[0])):
            pid = str(sq_task.get("parentTaskId") or "")
            if not pid:
                continue
            sid = str(sq_task.get("sessionId") or "")
            if not sid or sid in FORBIDDEN_HELDOUT_SESSIONS:
                continue
            role = str(sq_task.get("role") or "")
            if role not in CHILD_HARVEST_ROLES:
                continue
            state = str(sq_task.get("state") or "UNSPECIFIED")
            err_txt = str(sq_task.get("error") or "")
            if state != "SUCCEEDED" or err_txt.strip():
                continue

            ep = str(sq_task.get("epoch") or "")
            obs = str(sq_task.get("observerId") or "")
            rev = int(sq_task.get("revision") or 0)
            snap = sq["snapshots_by_key"].get((sid, ep, obs, rev))
            parent = parent_by_tid.get(pid)
            game = (parent or {}).get("game") or infer_game(
                game_id=(snap or {}).get("game_id") or sq["session_game_ids"].get(sid),
                session_id=sid,
                observer_id=obs,
                run_dir=run_dir,
            )
            raw_orders = sq_task.get("draftedOrders") or sq["orders_by_task"].get(tid, [])
            orders = _normalize_orders(raw_orders, sq["orders_by_id"])
            order_kind_counts = Counter(o["action_kind"] for o in orders)
            concrete_cnt = sum(cnt for ak, cnt in order_kind_counts.items() if ak in CONCRETE_ORDER_ACTIONS)
            directive_cnt = order_kind_counts.get("DIRECTIVE", 0)
            answer_txt = str(sq_task.get("answer") or "")
            standing_orders_txt = sq_task.get("standingOrders") or (parent or {}).get("standing_orders") or sq["standing_orders_by_persp"].get((sid, ep, obs), "")
            ctraj: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "record_id": f"{sid}:{tid}",
                "game": game,
                "run_dir": str(run_dir),
                "run_outcome": run_outcome,
                "run_outcome_tag": run_outcome_tag,
                "session_id": sid,
                "epoch": ep,
                "observer_id": obs,
                "task_id": tid,
                "parent_task_id": pid,
                "is_child_task": True,
                "evidence_id": str(sq_task.get("evidenceId") or (snap or {}).get("evidence_id") or ""),
                "turn_or_cycle": (parent or {}).get("turn_or_cycle") or (snap or {}).get("turn"),
                "turn_or_cycle_kind": (parent or {}).get("turn_or_cycle_kind") or ("turn" if game == "hex_of_steel" else "cycle"),
                "chunk_index": (parent or {}).get("chunk_index", 0),
                "chunk_local_step": (parent or {}).get("chunk_local_step"),
                "revision": rev,
                "utc_start": str(sq_task.get("createdAt") or ""),
                "utc_end": str(sq_task.get("updatedAt") or ""),
                "sim_time": str((snap or {}).get("sim_time") or ""),
                "role": role,
                "mode": str(sq_task.get("mode") or (parent or {}).get("mode") or "BRIEFING"),
                "state": state,
                "model": str(sq_task.get("model") or ""),
                "provider": str(sq_task.get("provider") or ""),
                "thinking_effort": str(sq_task.get("thinkingEffort") or "off"),
                "question": str(sq_task.get("question") or (parent or {}).get("question") or ""),
                "standing_orders": standing_orders_txt,
                "included_observations": int(sq_task.get("includedObservations") or 0),
                "omitted_observations": int(sq_task.get("omittedObservations") or 0),
                "wall_ms": int(sq_task.get("elapsedMs") or 0),
                "elapsed_ms": int(sq_task.get("elapsedMs") or 0),
                "prompt_tokens": int(sq_task.get("promptTokens") or 0),
                "completion_tokens": int(sq_task.get("completionTokens") or 0),
                "error": err_txt,
                "answer": answer_txt,
                "assessments": sq_task.get("assessments") or [],
                "orders": orders,
                "order_action_kind_counts": dict(sorted(order_kind_counts.items())),
                "concrete_order_count": concrete_cnt,
                "directive_order_count": directive_cnt,
                "children": [],
                "child_stats": {"total": 0, "succeeded": 0, "failed": 0, "total_elapsed_ms": 0, "total_prompt_tokens": 0, "total_completion_tokens": 0},
                "situation": copy.deepcopy((parent or {}).get("situation") or {
                    "own_units": (snap or {}).get("own_units_count"),
                    "contacts": (snap or {}).get("contacts_count"),
                    "hostile_contacts": (snap or {}).get("hostile_contacts_count"),
                    "deltas": {},
                }),
                "telemetry_source": (parent or {}).get("telemetry_source") or "sqlite_only",
                "execution": copy.deepcopy((parent or {}).get("execution") or {
                    "commands_total": 0, "commands_applied": 0, "commands_rejected": 0,
                    "apply_rate": None, "applied_by_action": {}, "rejected_by_action": {},
                    "summary_actions": {}, "confirm_dialogs": 0,
                }),
                "safety": {
                    "friendly_fire_flag": _detect_friendly_fire(orders, answer_txt, snap),
                    "error_flag": False,
                },
            }
            c_reward, c_tier = _score_trajectory(ctraj)
            ctraj["execution_reward"] = c_reward
            ctraj["quality_tier"] = c_tier
            ctraj["content_hash"] = _canonical_content_hash(ctraj)
            if c_tier == "gold" and not ctraj["safety"]["friendly_fire_flag"]:
                child_trajectories.append(scrub_obj(ctraj, scrub_counter))
                snap_for_record[ctraj["record_id"]] = snap

    # 6. Optional dataset-tool prompt export (with full evidence/task_meta when trimming/validating)
    all_prompt_trajs = trajectories + child_trajectories
    exported_full: dict[str, dict[str, Any]] = {}
    if export_prompts:
        exported_full = export_prompts_via_dataset_tool(
            dataset_tool, routing_cfg, db_path, all_prompt_trajs, return_full=True
        )

    # 7. Optional trim-concise-json + Rust dataset-tool validate-completion gate
    trim_stats = {"trimmed_validated": 0, "fallback_untrimmed": 0, "validation_rejected": 0}
    validated_completions: dict[str, tuple[str, bool]] = {}
    if trim_concise_json:
        candidates_to_val: list[tuple[str, str, dict[str, Any]]] = []
        pending_fallback: list[tuple[str, str, dict[str, Any]]] = []
        for t in all_prompt_trajs:
            is_child = bool(t.get("is_child_task"))
            if is_child:
                if t["quality_tier"] != "gold":
                    continue
            elif t["quality_tier"] not in ("gold", "silver"):
                continue
            if t.get("state") != "SUCCEEDED" or t["safety"]["error_flag"] or t["safety"]["friendly_fire_flag"]:
                continue
            rid = t["record_id"]
            trimmed_txt = scrub_text(format_wire_completion(t, trim_concise=True), scrub_counter)
            if not trimmed_txt:
                continue
            exp_obj = exported_full.get(rid)
            if exp_obj and dataset_tool.is_file() and exp_obj.get("task_meta") and exp_obj.get("evidence"):
                candidates_to_val.append((rid, trimmed_txt, {
                    "task_meta": exp_obj["task_meta"],
                    "evidence": exp_obj["evidence"],
                    "review": exp_obj.get("review"),
                    "response": {"done": True, "message": {"content": trimmed_txt}},
                }))
            else:
                validated_completions[rid] = (trimmed_txt, False)
                trim_stats["trimmed_validated"] += 1

        if candidates_to_val:
            val_res_list = validate_completions_via_dataset_tool(dataset_tool, [x[2] for x in candidates_to_val])
            traj_by_rid = {t["record_id"]: t for t in all_prompt_trajs}
            for (rid, trimmed_txt, _payload), vres in zip(candidates_to_val, val_res_list):
                if vres.get("valid"):
                    validated_completions[rid] = (trimmed_txt, True)
                    trim_stats["trimmed_validated"] += 1
                else:
                    untrimmed_txt = scrub_text(format_wire_completion(traj_by_rid[rid], trim_concise=False), scrub_counter)
                    exp_obj = exported_full[rid]
                    pending_fallback.append((rid, untrimmed_txt, {
                        "task_meta": exp_obj["task_meta"],
                        "evidence": exp_obj["evidence"],
                        "review": exp_obj.get("review"),
                        "response": {"done": True, "message": {"content": untrimmed_txt}},
                    }))
            if pending_fallback:
                fb_res_list = validate_completions_via_dataset_tool(dataset_tool, [x[2] for x in pending_fallback])
                for (rid, untrimmed_txt, _payload), vres in zip(pending_fallback, fb_res_list):
                    if vres.get("valid"):
                        validated_completions[rid] = (untrimmed_txt, True)
                        trim_stats["fallback_untrimmed"] += 1
                    else:
                        trim_stats["validation_rejected"] += 1

    # 8. Build SFT candidates and prompt map (for DPO reuse)
    sft_candidates: list[dict[str, Any]] = []
    prompts_by_record: dict[str, tuple[list[dict[str, str]], str]] = {}

    for traj in all_prompt_trajs:
        rid = traj["record_id"]
        if rid in exported_full:
            exp_obj = exported_full[rid]
            prompt_msgs = [
                {"role": "system", "content": scrub_text(str(exp_obj["system_with_addon"]), scrub_counter)},
                {"role": "user", "content": scrub_text(str(exp_obj["user"]), scrub_counter)},
            ]
            prompt_src = "dataset_tool"
        else:
            prompt_msgs = scrub_obj(reconstruct_prompt_messages(traj, snap_for_record.get(rid)), scrub_counter)
            prompt_src = "reconstructed"
        if not traj.get("is_child_task"):
            prompts_by_record[rid] = (prompt_msgs, prompt_src)

        if traj.get("is_child_task"):
            if traj["quality_tier"] != "gold":
                continue
        elif traj["quality_tier"] not in ("gold", "silver"):
            continue
        if traj.get("state") != "SUCCEEDED":
            continue
        if traj["safety"]["error_flag"] or traj["safety"]["friendly_fire_flag"]:
            continue

        validate_passed = None
        if trim_concise_json:
            if rid not in validated_completions:
                continue
            completion_txt, validate_passed = validated_completions[rid]
        else:
            completion_txt = scrub_text(format_assistant_completion(traj), scrub_counter)
        if not completion_txt:
            continue

        eff_raw = (traj.get("thinking_effort") or "low").strip().lower()
        reasoning_effort = "none" if eff_raw in ("off", "none") else "low"
        msgs = prompt_msgs + [{"role": "assistant", "content": completion_txt}]
        msg_hash = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()[:24]
        ak_counts = traj.get("order_action_kind_counts") or {}
        concrete_actions = sorted(ak for ak, cnt in ak_counts.items() if ak in PREFERRED_CONCRETE_ORDER_ACTIONS and cnt > 0)

        sft_row: dict[str, Any] = {
            "candidate_id": rid,
            "content_hash": msg_hash,
            "reasoning_effort": reasoning_effort,
            "scenario": f"{traj['game']}:{traj['session_id'][:12]}",
            "kind": (
                f"child_{ROLE_SHORT_FOR_TOOL.get(traj['role'], traj['role'].lower())}_{'order' if traj['mode'] == 'DRAFT_ORDERS' else 'brief'}"
                if traj.get("is_child_task")
                else f"{traj['role'].lower()}_{traj['mode'].lower()}"
            ),
            "quality_tier": traj["quality_tier"],
            "execution_reward": traj["execution_reward"],
            "messages": msgs,
            "metadata": {
                "schema_version": SCHEMA_VERSION,
                "game": traj["game"],
                "run_dir": traj["run_dir"],
                "run_outcome_tag": traj["run_outcome_tag"],
                "session_id": traj["session_id"],
                "epoch": traj["epoch"],
                "observer_id": traj["observer_id"],
                "task_id": traj["task_id"],
                "evidence_id": traj["evidence_id"],
                "role": traj["role"],
                "mode": traj["mode"],
                "state": traj["state"],
                "revision": traj["revision"],
                "turn_or_cycle": traj["turn_or_cycle"],
                "chunk_index": traj.get("chunk_index", 0),
                "quality_tier": traj["quality_tier"],
                "execution_reward": traj["execution_reward"],
                "concrete_order_count": traj["concrete_order_count"],
                "directive_order_count": traj["directive_order_count"],
                "order_action_kind_counts": ak_counts,
                "concrete_order_actions": concrete_actions,
                "apply_rate": traj["execution"]["apply_rate"],
                "telemetry_source": traj["telemetry_source"],
                "prompt_source": prompt_src,
                "is_child_task": bool(traj.get("is_child_task", False)),
                **({"parent_task_id": traj["parent_task_id"]} if traj.get("parent_task_id") else {}),
                **({"validate_completion_passed": validate_passed} if validate_passed is not None else {}),
            },
        }
        if relabel_zero_thinking:
            sft_row = relabel_zero_thinking_effort(sft_row)
        sft_candidates.append(sft_row)

    run_sessions = sorted({t["session_id"] for t in trajectories})
    run_steps: set[tuple[str, int]] = {
        (t["session_id"], int(t["turn_or_cycle"]))
        for t in trajectories
        if t.get("turn_or_cycle") is not None
    }
    # Include all non-heldout turn_summary / cycle_summary monotonic steps (captures cycles without XO consults)
    for sum_sid, sum_step in dl["turn_summary_steps"] | dl["cycle_summary_steps"]:
        eff_sid = sum_sid or (run_sessions[0] if run_sessions else "")
        if eff_sid not in FORBIDDEN_HELDOUT_SESSIONS:
            run_steps.add((eff_sid, int(sum_step)))

    has_summary = (
        any(t["telemetry_source"] in ("turn_summary", "cycle_summary") for t in trajectories)
        or dl["turn_summaries_count"] > 0
        or dl["cycle_summaries_count"] > 0
    )
    run_meta = {
        "run_dir": str(run_dir),
        "game": trajectories[0]["game"] if trajectories else game_hint,
        "sessions": run_sessions,
        "turns_or_cycles": len(run_steps),
        "consultations": len(trajectories),
        "summary_outcome_tag": run_outcome_tag,
        "has_turn_or_cycle_summary": has_summary,
        "chunks_detected": max(1, max(dl["chunk_count_by_kind"].values(), default=1)),
        "last_ingested_utc": utc_now(),
    }

    return {
        "trajectories": trajectories,
        "child_trajectories": child_trajectories,
        "sft_candidates": sft_candidates,
        "prompts_by_record": prompts_by_record,
        "run_meta": run_meta,
        "observed_steps": run_steps,
        "heldout_sessions_skipped_count": len(heldout_sessions_seen),
        "heldout_records_skipped_count": heldout_records_skipped,
        "trim_stats": trim_stats,
    }


# ---------------------------------------------------------------------------
# Same-prompt DPO preference pair synthesis (strict zero cross-turn mismatch)
# ---------------------------------------------------------------------------


def _prompt_hash(prompt_messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    """Canonical sha256 prefix over full prompt message prefix (plus optional tool schemas)."""
    payload: Any = {"messages": prompt_messages, "tools": tools} if tools else prompt_messages
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def extract_completion_entity_ids(content: str) -> set[str]:
    """Extract target unit, observation, and assessment entity IDs from structured JSON."""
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


def validate_same_prompt_dpo_pair(pair: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify a DPO pair contrasts completions for the exact same prompt with zero foreign IDs."""
    reasons: list[str] = []
    md = pair.get("metadata") or {}
    if md.get("same_prompt") is not True:
        reasons.append("metadata.same_prompt_not_true")

    ch_prov = md.get("chosen_provenance") or {}
    rej_prov = md.get("rejected_provenance") or {}
    pair_source = str(md.get("pair_source") or "")
    ch_ph = str(md.get("chosen_prompt_hash") or "")
    rej_ph = str(md.get("rejected_prompt_hash") or "")
    if not ch_ph or not rej_ph or ch_ph != rej_ph:
        reasons.append("prompt_hash_mismatch")

    if pair_source == "observed_same_prompt":
        csid = str(ch_prov.get("session_id") or "")
        rsid = str(rej_prov.get("session_id") or "")
        if not csid or csid != rsid:
            reasons.append("observed_session_mismatch")

    p_msgs = pair.get("prompt_messages") or []
    prompt_blob = json.dumps(p_msgs, ensure_ascii=False)
    ch_content = str((pair.get("chosen") or {}).get("content") or "")
    rej_content = str((pair.get("rejected") or {}).get("content") or "")
    ch_ids = extract_completion_entity_ids(ch_content)
    rej_ids = extract_completion_entity_ids(rej_content)
    for eid in sorted(rej_ids):
        if eid not in ch_ids and eid not in prompt_blob:
            reasons.append(f"foreign_rejected_entity:{eid}")

    return (len(reasons) == 0, reasons)


def _build_synthetic_same_prompt_negatives(
    ch: dict[str, Any],
    ch_content: str,
    max_count: int,
) -> list[tuple[str, str]]:
    """Build deterministic same-prompt synthetic negatives strictly from `chosen` (zero foreign IDs)."""
    if max_count <= 0:
        return []
    try:
        ch_obj = json.loads(ch_content)
    except Exception:
        return []
    if not isinstance(ch_obj, dict):
        return []

    mode = ch["mode"]
    negatives: list[tuple[str, str]] = []
    seen_contents: set[str] = {ch_content}

    def _add(strategy: str, obj: dict[str, Any]) -> None:
        if len(negatives) >= max_count:
            return
        rendered = json.dumps(obj, ensure_ascii=False)
        if rendered and rendered not in seen_contents:
            seen_contents.add(rendered)
            negatives.append((strategy, rendered))

    if mode == "DRAFT_ORDERS" and isinstance(ch_obj.get("draft_orders"), list) and ch_obj["draft_orders"]:
        drafts = ch_obj["draft_orders"]
        has_concrete = any(
            isinstance(o, dict) and str(o.get("action_kind") or "").upper() in PREFERRED_CONCRETE_ORDER_ACTIONS
            for o in drafts
        )
        if has_concrete:
            bad = copy.deepcopy(ch_obj)
            for o in bad["draft_orders"]:
                if not isinstance(o, dict):
                    continue
                if str(o.get("action_kind") or "").upper() in PREFERRED_CONCRETE_ORDER_ACTIONS:
                    o["action_kind"] = "DIRECTIVE"
                    o.pop("destination", None)
                    o["target_observation_id"] = ""
                    o["body"] = "Monitor the sector and maintain readiness as conditions permit."
            _add("synthetic:concrete_orders_vs_directive_only", bad)

        bad_dup = copy.deepcopy(ch_obj)
        bad_dup["draft_orders"].append(copy.deepcopy(bad_dup["draft_orders"][0]))
        _add("synthetic:duplicate_order", bad_dup)

        if len(negatives) < max_count:
            bad_causal = copy.deepcopy(ch_obj)
            if isinstance(bad_causal["draft_orders"][0], dict):
                bad_causal["draft_orders"][0]["body"] = (
                    str(bad_causal["draft_orders"][0].get("body") or "")
                    + " Enemy target is confirmed destroyed and neutralized."
                ).strip()
            _add("synthetic:causal_destruction_claim", bad_causal)

    elif mode == "BRIEFING" and isinstance(ch_obj.get("assessments"), list) and ch_obj["assessments"]:
        items = ch_obj["assessments"]
        has_entities = any(
            isinstance(a, dict) and bool(a.get("entity_ids") or a.get("entityIds"))
            for a in items
        )
        if has_entities:
            bad_zero = copy.deepcopy(ch_obj)
            first = copy.deepcopy(bad_zero["assessments"][0])
            if isinstance(first, dict):
                first["topic"] = "COVERAGE_LIMIT"
                first["entity_ids"] = []
                first.pop("entityIds", None)
                bad_zero["assessments"] = [first]
                _add("synthetic:zero_entity_collapse", bad_zero)

        bad_dup_topic = copy.deepcopy(ch_obj)
        bad_dup_topic["assessments"].append(copy.deepcopy(bad_dup_topic["assessments"][0]))
        _add("synthetic:duplicate_topic", bad_dup_topic)

        if len(negatives) < max_count:
            bad_causal_b = copy.deepcopy(ch_obj)
            first_b = bad_causal_b["assessments"][0]
            if isinstance(first_b, dict):
                base_txt = str(first_b.get("text") or "").strip()
                first_b["text"] = (
                    f"{base_txt} Unit disappeared from sensor coverage and is confirmed destroyed and sunk."
                ).strip()
                first_b["uncertainty"] = "None; destruction confirmed."
            _add("synthetic:causal_destruction_claim", bad_causal_b)

    return negatives


def build_dpo_candidates(
    trajectories: list[dict[str, Any]],
    prompts_by_record: dict[str, tuple[list[dict[str, str]], str]],
    max_pairs_per_chosen: int = 2,
    min_reward_margin: float = 0.15,
) -> list[dict[str, Any]]:
    """Construct strictly same-prompt contrastive `(prompt, chosen, rejected, metadata)` pairs.

    Observed negatives are paired ONLY when `(session_id, prompt_hash)` matches `chosen`
    exactly. When no observed same-prompt negative exists for a `chosen` turn, deterministic
    same-prompt synthetic negatives derived strictly from `chosen` are generated so no foreign
    unit/contact IDs ever appear in `rejected`.
    """
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    prompt_info: dict[str, tuple[list[dict[str, str]], str, str]] = {}
    for t in trajectories:
        if t.get("session_id") in FORBIDDEN_HELDOUT_SESSIONS:
            continue
        rid = t["record_id"]
        if rid in prompts_by_record:
            p_msgs, p_src = prompts_by_record[rid]
        else:
            p_msgs, p_src = reconstruct_prompt_messages(t, None), "reconstructed"
        p_hash = _prompt_hash(p_msgs)
        prompt_info[rid] = (p_msgs, p_src, p_hash)
        by_group.setdefault((t["game"], t["mode"]), []).append(t)

    pairs: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()

    for (game, mode), group in sorted(by_group.items()):
        # Chosen pool: high-signal, error-free, friendly-fire-free consultations
        chosens = [
            t
            for t in group
            if not t["safety"]["error_flag"]
            and not t["safety"]["friendly_fire_flag"]
            and (
                t["quality_tier"] == "gold"
                or (
                    t["quality_tier"] == "silver"
                    and t["execution_reward"] >= 0.58
                    and (mode != "DRAFT_ORDERS" or t["concrete_order_count"] >= 1)
                )
            )
        ]
        # Observed rejected pool (matched ONLY on identical session_id + prompt_hash)
        rejecteds = [
            t
            for t in group
            if (
                t["quality_tier"] in ("bronze", "rejected")
                or (mode == "DRAFT_ORDERS" and t["concrete_order_count"] == 0)
                or (t["execution"]["commands_total"] > 0 and t["execution"]["commands_applied"] == 0)
                or t["safety"]["error_flag"]
                or t["safety"]["friendly_fire_flag"]
            )
        ]

        rejecteds_by_prompt: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for rej in rejecteds:
            _pm, _ps, r_ph = prompt_info[rej["record_id"]]
            rejecteds_by_prompt.setdefault((rej["session_id"], r_ph), []).append(rej)

        chosens.sort(key=lambda t: (-t["execution_reward"], t["record_id"]))

        for ch in chosens:
            ch_content = format_assistant_completion(ch)
            if not ch_content:
                continue
            ch_prompt_msgs, ch_prompt_src, ch_ph = prompt_info[ch["record_id"]]
            eff_raw = (ch.get("thinking_effort") or "low").strip().lower()
            reasoning_effort = "none" if eff_raw in ("off", "none") else "low"
            prompt_text = ch_prompt_msgs[-1]["content"] if ch_prompt_msgs else ""

            def _chosen_provenance(traj: dict[str, Any]) -> dict[str, Any]:
                return {
                    "session_id": traj["session_id"],
                    "task_id": traj["task_id"],
                    "turn_or_cycle": traj["turn_or_cycle"],
                    "quality_tier": traj["quality_tier"],
                    "execution_reward": traj["execution_reward"],
                    "concrete_order_count": traj["concrete_order_count"],
                    "directive_order_count": traj["directive_order_count"],
                    "apply_rate": traj["execution"]["apply_rate"],
                    "run_dir": traj["run_dir"],
                }

            # Priority 1: Observed same-prompt negatives (identical session_id & prompt_hash)
            same_prompt_rejs = rejecteds_by_prompt.get((ch["session_id"], ch_ph), [])
            scored_negs: list[tuple[tuple[int, float, str], dict[str, Any], str]] = []
            for rej in same_prompt_rejs:
                if rej["record_id"] == ch["record_id"]:
                    continue
                margin = round(ch["execution_reward"] - rej["execution_reward"], 4)
                if margin < min_reward_margin:
                    continue
                rej_content = format_assistant_completion(rej)
                if not rej_content or rej_content == ch_content:
                    continue

                if rej["safety"]["friendly_fire_flag"]:
                    strategy = "safe_orders_vs_friendly_fire"
                    prio = 4
                elif rej["safety"]["error_flag"] or (
                    rej["execution"]["commands_total"] > 0 and rej["execution"]["commands_applied"] == 0
                ):
                    strategy = "high_execution_vs_failed_execution"
                    prio = 3
                elif mode == "DRAFT_ORDERS" and ch["concrete_order_count"] >= 1 and rej["concrete_order_count"] == 0:
                    strategy = "concrete_orders_vs_directive_only"
                    prio = 3
                elif mode == "BRIEFING":
                    strategy = "grounded_briefing_vs_low_signal_briefing"
                    prio = 2
                else:
                    strategy = "high_reward_vs_low_reward_same_prompt"
                    prio = 1

                scored_negs.append(((-prio, -margin, rej["record_id"]), rej, strategy))

            scored_negs.sort(key=lambda x: x[0])

            added = 0
            for _sort_key, rej, strategy in scored_negs:
                if added >= max_pairs_per_chosen:
                    break
                pair_id = hashlib.sha256(
                    f"{game}|{mode}|{ch['record_id']}|{rej['record_id']}".encode("utf-8")
                ).hexdigest()[:24]
                if pair_id in seen_pair_ids:
                    continue

                rej_content = format_assistant_completion(rej)
                _rp_msgs, _rp_src, rej_ph = prompt_info[rej["record_id"]]
                margin = round(ch["execution_reward"] - rej["execution_reward"], 4)

                candidate_pair = {
                    "pair_id": pair_id,
                    "reasoning_effort": reasoning_effort,
                    "scenario": f"{game}:{ch['session_id'][:12]}",
                    "reason": strategy,
                    "prompt": prompt_text,
                    "prompt_messages": ch_prompt_msgs,
                    "chosen": {
                        "content": ch_content,
                        "record_id": ch["record_id"],
                        "quality_tier": ch["quality_tier"],
                        "execution_reward": ch["execution_reward"],
                    },
                    "rejected": {
                        "content": rej_content,
                        "record_id": rej["record_id"],
                        "quality_tier": rej["quality_tier"],
                        "execution_reward": rej["execution_reward"],
                    },
                    "metadata": {
                        "schema_version": SCHEMA_VERSION,
                        "game": game,
                        "mode": mode,
                        "pairing_strategy": strategy,
                        "pair_source": "observed_same_prompt",
                        "same_prompt": True,
                        "same_session": True,
                        "chosen_prompt_hash": ch_ph,
                        "rejected_prompt_hash": rej_ph,
                        "reward_margin": margin,
                        "prompt_source": ch_prompt_src,
                        "chosen_provenance": _chosen_provenance(ch),
                        "rejected_provenance": _chosen_provenance(rej),
                    },
                }
                ok, _reasons = validate_same_prompt_dpo_pair(candidate_pair)
                if not ok:
                    continue
                seen_pair_ids.add(pair_id)
                pairs.append(candidate_pair)
                added += 1

            # Priority 2: When no observed same-prompt negative exists, synthesize strictly same-prompt negatives
            if added == 0:
                syn_negs = _build_synthetic_same_prompt_negatives(ch, ch_content, max_pairs_per_chosen)
                for strategy, rej_content in syn_negs:
                    if added >= max_pairs_per_chosen:
                        break
                    pair_id = hashlib.sha256(
                        f"{game}|{mode}|{ch['record_id']}|{strategy}".encode("utf-8")
                    ).hexdigest()[:24]
                    if pair_id in seen_pair_ids:
                        continue
                    candidate_pair = {
                        "pair_id": pair_id,
                        "reasoning_effort": reasoning_effort,
                        "scenario": f"{game}:{ch['session_id'][:12]}",
                        "reason": strategy,
                        "prompt": prompt_text,
                        "prompt_messages": ch_prompt_msgs,
                        "chosen": {
                            "content": ch_content,
                            "record_id": ch["record_id"],
                            "quality_tier": ch["quality_tier"],
                            "execution_reward": ch["execution_reward"],
                        },
                        "rejected": {
                            "content": rej_content,
                            "record_id": f"{ch['record_id']}#{strategy}",
                            "quality_tier": "synthetic_negative",
                            "execution_reward": 0.0,
                        },
                        "metadata": {
                            "schema_version": SCHEMA_VERSION,
                            "game": game,
                            "mode": mode,
                            "pairing_strategy": strategy,
                            "pair_source": "synthetic_same_prompt",
                            "synthetic_from_record_id": ch["record_id"],
                            "same_prompt": True,
                            "same_session": True,
                            "chosen_prompt_hash": ch_ph,
                            "rejected_prompt_hash": ch_ph,
                            "reward_margin": round(max(min_reward_margin, ch["execution_reward"]), 4),
                            "prompt_source": ch_prompt_src,
                            "chosen_provenance": _chosen_provenance(ch),
                            "rejected_provenance": _chosen_provenance(ch),
                        },
                    }
                    ok, _reasons = validate_same_prompt_dpo_pair(candidate_pair)
                    if not ok:
                        continue
                    seen_pair_ids.add(pair_id)
                    pairs.append(candidate_pair)
                    added += 1

    return pairs


# ---------------------------------------------------------------------------
# Incremental merge, leak verification, and persistence
# ---------------------------------------------------------------------------


def _load_jsonl_if_exists(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def _telemetry_rank(src: str) -> int:
    return {
        "sqlite_only": 0,
        "decision_log_commands": 1,
        "turn_summary": 2,
        "cycle_summary": 2,
    }.get(src, 0)


def _percentile(values: list[int | float], pct: float) -> float | None:
    if not values:
        return None
    sv = sorted(values)
    if len(sv) == 1:
        return float(sv[0])
    pos = (len(sv) - 1) * pct
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sv[lo])
    return float(sv[lo] + (sv[hi] - sv[lo]) * (pos - lo))


def assert_zero_leakage(rows: list[dict[str, Any]], label: str) -> None:
    """Hard safety gate: fail loudly if any Gate B heldout session ID appears anywhere."""
    for idx, row in enumerate(rows):
        blob = json.dumps(row, ensure_ascii=False)
        for forbidden in FORBIDDEN_HELDOUT_SESSIONS:
            if forbidden in blob:
                raise AssertionError(f"HELDOUT LEAK DETECTED in {label}[{idx}]: {forbidden}")


def collect_and_write(
    run_dirs: list[Path],
    *,
    scan_var: bool = False,
    var_dir: Path = DEFAULT_VAR_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    export_prompts: bool = False,
    dataset_tool: Path = DEFAULT_DATASET_TOOL,
    routing_cfg: Path = DEFAULT_ROUTING_CFG,
    max_dpo_pairs_per_chosen: int = 2,
    build_train_splits: bool = False,
    val_ratio: float = 0.15,
    split_seed: int = 3407,
    include_child_tasks: bool = False,
    trim_concise_json: bool = False,
    relabel_zero_thinking: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectories.jsonl"
    sft_path = out_dir / "sft_candidates.jsonl"
    dpo_path = out_dir / "dpo_candidates.jsonl"
    manifest_path = out_dir / "manifest.json"

    # Load existing outputs for idempotent incremental merging
    existing_trajs = _load_jsonl_if_exists(traj_path)
    existing_sft = _load_jsonl_if_exists(sft_path)
    existing_dpo = _load_jsonl_if_exists(dpo_path)
    existing_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}

    # Index existing trajectories by (session_id, task_id) and content_hash
    merged_trajs: dict[tuple[str, str], dict[str, Any]] = {}
    seen_traj_hashes: set[str] = set()
    for t in existing_trajs:
        sid = str(t.get("session_id") or "")
        tid = str(t.get("task_id") or "")
        if not sid or not tid or sid in FORBIDDEN_HELDOUT_SESSIONS:
            continue
        merged_trajs[(sid, tid)] = t
        if t.get("content_hash"):
            seen_traj_hashes.add(str(t["content_hash"]))

    merged_sft: dict[tuple[str, str], dict[str, Any]] = {}
    seen_sft_hashes: set[str] = set()
    prompts_by_record: dict[str, tuple[list[dict[str, str]], str]] = {}
    for s in existing_sft:
        md = s.get("metadata") or {}
        sid = str(md.get("session_id") or "")
        tid = str(md.get("task_id") or "")
        if not sid or not tid or sid in FORBIDDEN_HELDOUT_SESSIONS:
            continue
        merged_sft[(sid, tid)] = s
        if s.get("content_hash"):
            seen_sft_hashes.add(str(s["content_hash"]))
        msgs = s.get("messages") or []
        if len(msgs) >= 3 and msgs[-1].get("role") == "assistant":
            prompts_by_record[f"{sid}:{tid}"] = (list(msgs[:-1]), str(md.get("prompt_source") or "reconstructed"))
        elif len(msgs) >= 2:
            prompts_by_record[f"{sid}:{tid}"] = (list(msgs[:2]), str(md.get("prompt_source") or "reconstructed"))

    merged_dpo: dict[str, dict[str, Any]] = {}
    for d in existing_dpo:
        pid = str(d.get("pair_id") or "")
        md = d.get("metadata") or {}
        csid = str((md.get("chosen_provenance") or {}).get("session_id") or "")
        rsid = str((md.get("rejected_provenance") or {}).get("session_id") or "")
        if not pid or csid in FORBIDDEN_HELDOUT_SESSIONS or rsid in FORBIDDEN_HELDOUT_SESSIONS:
            continue
        ok, _reasons = validate_same_prompt_dpo_pair(d)
        if not ok:
            continue
        merged_dpo[pid] = d

    runs_by_dir: dict[str, dict[str, Any]] = {
        str(r["run_dir"]): r
        for r in existing_manifest.get("runs", [])
        if isinstance(r, dict) and r.get("run_dir")
    }

    scrub_counter = {"scrubbed": 0}
    heldout_sessions_skipped_count = 0
    heldout_records_skipped_count = 0
    observed_steps_all: set[tuple[str, int]] = set()

    trim_stats_totals = {"trimmed_validated": 0, "fallback_untrimmed": 0, "validation_rejected": 0}
    targets = discover_run_units(run_dirs, scan_var=scan_var, var_dir=var_dir)
    for target_dir, summary_path in targets:
        ing = ingest_run(
            target_dir,
            summary_path,
            export_prompts=export_prompts,
            dataset_tool=dataset_tool,
            routing_cfg=routing_cfg,
            scrub_counter=scrub_counter,
            include_child_tasks=include_child_tasks,
            trim_concise_json=trim_concise_json,
            relabel_zero_thinking=relabel_zero_thinking,
        )
        for k in trim_stats_totals:
            trim_stats_totals[k] += int((ing.get("trim_stats") or {}).get(k, 0))
        heldout_sessions_skipped_count += ing["heldout_sessions_skipped_count"]
        heldout_records_skipped_count += ing["heldout_records_skipped_count"]
        runs_by_dir[str(target_dir)] = ing["run_meta"]
        prompts_by_record.update(ing["prompts_by_record"])
        observed_steps_all.update(ing.get("observed_steps") or set())

        for t in ing["trajectories"]:
            key = (t["session_id"], t["task_id"])
            chash = t["content_hash"]
            if key in merged_trajs:
                prev = merged_trajs[key]
                should_upgrade = (
                    _telemetry_rank(t["telemetry_source"]) > _telemetry_rank(str(prev.get("telemetry_source", "")))
                    or (prev.get("run_outcome_tag") in ("", "unknown", None) and t.get("run_outcome_tag") not in ("", "unknown", None))
                    or ("chunk_index" not in prev)
                )
                if should_upgrade:
                    merged_trajs[key] = t
                continue
            if chash in seen_traj_hashes:
                continue
            merged_trajs[key] = t
            seen_traj_hashes.add(chash)

        for s in ing["sft_candidates"]:
            md = s["metadata"]
            key = (md["session_id"], md["task_id"])
            chash = s["content_hash"]
            if key in merged_sft:
                prev_md = merged_sft[key].get("metadata") or {}
                should_upgrade = (
                    (md.get("prompt_source") == "dataset_tool" and prev_md.get("prompt_source") != "dataset_tool")
                    or _telemetry_rank(str(md.get("telemetry_source", ""))) > _telemetry_rank(str(prev_md.get("telemetry_source", "")))
                    or (prev_md.get("run_outcome_tag") in ("", "unknown", None) and md.get("run_outcome_tag") not in ("", "unknown", None))
                    or ("concrete_order_actions" not in prev_md)
                    or (trim_concise_json and not prev_md.get("validate_completion_passed") and md.get("validate_completion_passed"))
                )
                if should_upgrade:
                    merged_sft[key] = s
                continue
            if chash in seen_sft_hashes:
                continue
            merged_sft[key] = s
            seen_sft_hashes.add(chash)

    final_trajs = sorted(
        merged_trajs.values(),
        key=lambda t: (
            t["game"],
            t["session_id"],
            int(t.get("chunk_index") or 0),
            t.get("turn_or_cycle") or 0,
            t.get("revision") or 0,
            t["task_id"],
        ),
    )
    final_sft = sorted(
        merged_sft.values(),
        key=lambda s: (
            s["metadata"]["game"],
            s["metadata"]["session_id"],
            int(s["metadata"].get("chunk_index") or 0),
            s["metadata"].get("turn_or_cycle") or 0,
            s["candidate_id"],
        ),
    )

    # Synthesize fresh DPO pairs across the full deduplicated trajectory pool and merge idempotently
    fresh_dpo = build_dpo_candidates(
        final_trajs,
        prompts_by_record,
        max_pairs_per_chosen=max_dpo_pairs_per_chosen,
    )
    for pair in fresh_dpo:
        pid = pair["pair_id"]
        if pid not in merged_dpo:
            merged_dpo[pid] = pair
        else:
            # Upgrade prompt_source if dataset_tool became available
            if (
                pair["metadata"].get("prompt_source") == "dataset_tool"
                and merged_dpo[pid]["metadata"].get("prompt_source") != "dataset_tool"
            ):
                merged_dpo[pid] = pair

    final_dpo = sorted(merged_dpo.values(), key=lambda d: (d["metadata"]["game"], d["metadata"]["mode"], d["pair_id"]))

    if relabel_zero_thinking:
        final_sft = [relabel_zero_thinking_effort(s) for s in final_sft]
        final_dpo = [relabel_zero_thinking_effort(d) for d in final_dpo]

    # Final hard leak & secret verification BEFORE writing any files!
    assert_zero_leakage(final_trajs, "trajectories")
    assert_zero_leakage(final_sft, "sft_candidates")
    assert_zero_leakage(final_dpo, "dpo_candidates")
    assert_zero_secrets(final_trajs, "trajectories")
    assert_zero_secrets(final_sft, "sft_candidates")
    assert_zero_secrets(final_dpo, "dpo_candidates")

    # Write JSONL files atomically-ish (full rewrite of deduplicated sorted corpus)
    for path, rows in ((traj_path, final_trajs), (sft_path, final_sft), (dpo_path, final_dpo)):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Build cumulative manifest
    games_summary: dict[str, dict[str, Any]] = {}
    quality_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    telemetry_counts: Counter[str] = Counter()
    prompt_source_counts: Counter[str] = Counter()
    order_action_totals: Counter[str] = Counter()
    all_sessions: set[str] = set()
    all_steps: set[tuple[str, int]] = set(observed_steps_all)
    latencies: list[int] = []
    xo_pt = xo_ct = child_tasks_total = child_pt = child_ct = 0
    cmd_total = cmd_applied = cmd_rejected = 0
    seen_cmd_steps: set[tuple[str, str, int, int | None]] = set()

    for t in final_trajs:
        g = t["game"]
        gs = games_summary.setdefault(
            g,
            {"runs": set(), "sessions": set(), "consultations": 0, "sft_candidates": 0, "dpo_candidates": 0},
        )
        gs["runs"].add(t["run_dir"])
        gs["sessions"].add(t["session_id"])
        gs["consultations"] += 1

        all_sessions.add(t["session_id"])
        if t.get("turn_or_cycle") is not None:
            all_steps.add((t["session_id"], int(t["turn_or_cycle"])))
        quality_counts[t["quality_tier"]] += 1
        mode_counts[t["mode"]] += 1
        telemetry_counts[t["telemetry_source"]] += 1
        for ak, cnt in (t.get("order_action_kind_counts") or {}).items():
            order_action_totals[ak] += int(cnt)
        if t.get("wall_ms"):
            latencies.append(int(t["wall_ms"]))
        xo_pt += int(t.get("prompt_tokens") or 0)
        xo_ct += int(t.get("completion_tokens") or 0)
        cs = t.get("child_stats") or {}
        child_tasks_total += int(cs.get("total") or 0)
        child_pt += int(cs.get("total_prompt_tokens") or 0)
        child_ct += int(cs.get("total_completion_tokens") or 0)
        ex = t.get("execution") or {}
        cmd_step_key = (t["run_dir"], t["session_id"], int(t.get("chunk_index") or 0), t.get("turn_or_cycle"))
        if cmd_step_key not in seen_cmd_steps:
            seen_cmd_steps.add(cmd_step_key)
            cmd_total += int(ex.get("commands_total") or 0)
            cmd_applied += int(ex.get("commands_applied") or 0)
            cmd_rejected += int(ex.get("commands_rejected") or 0)

    for s in final_sft:
        g = s["metadata"]["game"]
        gs = games_summary.setdefault(
            g,
            {"runs": set(), "sessions": set(), "consultations": 0, "sft_candidates": 0, "dpo_candidates": 0},
        )
        gs["sft_candidates"] += 1
        prompt_source_counts[s["metadata"].get("prompt_source", "reconstructed")] += 1

    for d in final_dpo:
        g = d["metadata"]["game"]
        gs = games_summary.setdefault(
            g,
            {"runs": set(), "sessions": set(), "consultations": 0, "sft_candidates": 0, "dpo_candidates": 0},
        )
        gs["dpo_candidates"] += 1

    games_serialized = {
        g: {
            "runs": len(info["runs"]),
            "sessions": len(info["sessions"]),
            "consultations": info["consultations"],
            "sft_candidates": info["sft_candidates"],
            "dpo_candidates": info["dpo_candidates"],
        }
        for g, info in sorted(games_summary.items())
    }

    split_manifest: dict[str, Any] | None = None
    if build_train_splits:
        _this_dir = str(Path(__file__).resolve().parent)
        if _this_dir not in sys.path:
            sys.path.insert(0, _this_dir)
        from train_splits import build_and_write_train_splits  # type: ignore

        split_manifest = build_and_write_train_splits(
            final_trajs,
            final_sft,
            prompts_by_record,
            out_dir,
            dpo_builder=build_dpo_candidates,
            forbidden_heldout_sessions=FORBIDDEN_HELDOUT_SESSIONS,
            preferred_concrete_actions=PREFERRED_CONCRETE_ORDER_ACTIONS,
            assert_zero_leakage=assert_zero_leakage,
            assert_zero_secrets=assert_zero_secrets,
            detect_friendly_fire_text=has_friendly_fire_violation_text,
            validate_same_prompt_dpo_pair=validate_same_prompt_dpo_pair,
            val_ratio=val_ratio,
            seed=split_seed,
            max_dpo_pairs_per_chosen=max_dpo_pairs_per_chosen,
            schema_version=SCHEMA_VERSION,
            relabel_zero_thinking=relabel_zero_thinking,
        )

    child_sft_count = sum(1 for s in final_sft if (s.get("metadata") or {}).get("is_child_task"))
    n_traj = len(final_trajs)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "updated_at_utc": utc_now(),
        "forbidden_heldout_sessions_count": len(FORBIDDEN_HELDOUT_SESSIONS),
        "heldout_sessions_skipped_count": heldout_sessions_skipped_count,
        "heldout_records_skipped_count": heldout_records_skipped_count,
        "secrets_scrubbed_count": scrub_counter["scrubbed"],
        "options": {
            "include_child_tasks": include_child_tasks,
            "trim_concise_json": trim_concise_json,
            "relabel_zero_thinking": relabel_zero_thinking,
            "max_dpo_pairs_per_chosen": max_dpo_pairs_per_chosen,
        },
        "trim_concise_stats": trim_stats_totals,
        "totals": {
            "runs": len(runs_by_dir),
            "sessions": len(all_sessions),
            "turns_or_cycles": len(all_steps),
            "unique_consultations": n_traj,
            "child_tasks": child_tasks_total,
            "child_sft_candidates": child_sft_count,
            "sft_candidates": len(final_sft),
            "dpo_candidates": len(final_dpo),
        },
        "games": games_serialized,
        "sessions": sorted(all_sessions),
        "quality_tier_counts": {
            tier: quality_counts.get(tier, 0) for tier in ("gold", "silver", "bronze", "rejected")
        },
        "mode_counts": dict(sorted(mode_counts.items())),
        "telemetry_source_counts": dict(sorted(telemetry_counts.items())),
        "prompt_source_counts": dict(sorted(prompt_source_counts.items())),
        "order_action_kind_counts": dict(sorted(order_action_totals.items())),
        "execution_command_totals": {
            "total": cmd_total,
            "applied": cmd_applied,
            "rejected": cmd_rejected,
            "apply_rate": round(cmd_applied / cmd_total, 4) if cmd_total > 0 else None,
        },
        "latency_ms": {
            "count": len(latencies),
            "min": min(latencies) if latencies else None,
            "p50": round(_percentile(latencies, 0.50), 1) if latencies else None,
            "mean": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "p95": round(_percentile(latencies, 0.95), 1) if latencies else None,
            "max": max(latencies) if latencies else None,
        },
        "tokens": {
            "prompt_tokens_total": xo_pt,
            "completion_tokens_total": xo_ct,
            "prompt_tokens_mean": round(xo_pt / n_traj, 1) if n_traj else 0.0,
            "completion_tokens_mean": round(xo_ct / n_traj, 1) if n_traj else 0.0,
            "child_prompt_tokens_total": child_pt,
            "child_completion_tokens_total": child_ct,
        },
        "runs": sorted(runs_by_dir.values(), key=lambda r: r["run_dir"]),
    }
    if split_manifest is not None:
        manifest["train_splits"] = {
            "split_manifest": str(out_dir / "split_manifest.json"),
            "split_strategy": split_manifest["split_strategy"],
            "sft_train": split_manifest["splits"]["sft_train"]["count"],
            "sft_val": split_manifest["splits"]["sft_val"]["count"],
            "dpo_train": split_manifest["splits"]["dpo_train"]["count"],
            "dpo_val": split_manifest["splits"]["dpo_val"]["count"],
            "hygiene": split_manifest["hygiene"],
        }

    assert_zero_leakage([manifest], "manifest")
    assert_zero_secrets([manifest], "manifest")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incrementally collect and aggregate live Hex of Steel and Sea Power playthrough data."
    )
    parser.add_argument(
        "--harness-repo",
        type=Path,
        default=REPO_ROOT,
        help=f"Path to Wargaming harness repo (default: {REPO_ROOT}).",
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        type=Path,
        default=[],
        help="Playthrough run directory (repeatable; supports flat or multi-game container directories).",
    )
    parser.add_argument(
        "--scan-var",
        action="store_true",
        help="Auto-discover playthrough directories matching `<var-dir>/playthrough-*`.",
    )
    parser.add_argument(
        "--var-dir",
        type=Path,
        default=None,
        help=f"Root directory scanned by --scan-var (default: <harness-repo>/var).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output corpus directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--export-prompts",
        action="store_true",
        help="Invoke `dataset-tool export-prompt` when built for Rust-parity system/user prompts.",
    )
    parser.add_argument(
        "--dataset-tool",
        type=Path,
        default=None,
        help="Path to built `dataset-tool` binary (default: <harness-repo>/target/debug/dataset-tool).",
    )
    parser.add_argument(
        "--routing-config",
        type=Path,
        default=None,
        help="Routing config passed to dataset-tool when --export-prompts is enabled.",
    )
    parser.add_argument(
        "--max-dpo-pairs-per-chosen",
        type=int,
        default=2,
        help="Maximum contrastive rejected turns paired per chosen turn (default: 2).",
    )
    parser.add_argument(
        "--build-train-splits",
        action="store_true",
        help=(
            "Build deterministic, session-grouped QLoRA-ready splits in --out-dir "
            "(`sft_train.jsonl`, `sft_val.jsonl`, `dpo_train.jsonl`, `dpo_val.jsonl`, `split_manifest.json`) "
            "compatible with `train/train_qlora.py`."
        ),
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Target validation fraction when --build-train-splits is enabled (default: 0.15).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=3407,
        help="Deterministic hash seed for train/val splitting (default: 3407).",
    )
    parser.add_argument(
        "--include-child-tasks",
        action="store_true",
        help="Harvest validated gold child G2/G3/G4 tasks with dataset-tool prompt parity.",
    )
    parser.add_argument(
        "--trim-concise-json",
        action="store_true",
        help="Format wire-valid completions, tighten verbose prose fields, and verify via dataset-tool validate-completion.",
    )
    parser.add_argument(
        "--relabel-zero-thinking",
        action="store_true",
        help="Option-A2 invariant: relabel zero-reasoning_content candidates to reasoning_effort='none'.",
    )
    args = parser.parse_args(argv)
    harness_repo = args.harness_repo.resolve()
    if args.var_dir is None:
        args.var_dir = harness_repo / "var"
    if args.dataset_tool is None:
        args.dataset_tool = harness_repo / "target" / "debug" / "dataset-tool"
    if args.routing_config is None:
        args.routing_config = harness_repo / "config" / "specialist-models.tycho-parallel3.json"
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.run_dir and not args.scan_var:
        print("Error: specify at least one --run-dir or pass --scan-var", file=sys.stderr)
        return 2

    manifest = collect_and_write(
        args.run_dir,
        scan_var=args.scan_var,
        var_dir=args.var_dir,
        out_dir=args.out_dir,
        export_prompts=args.export_prompts,
        dataset_tool=args.dataset_tool,
        routing_cfg=args.routing_config,
        max_dpo_pairs_per_chosen=args.max_dpo_pairs_per_chosen,
        build_train_splits=args.build_train_splits,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        include_child_tasks=args.include_child_tasks,
        trim_concise_json=args.trim_concise_json,
        relabel_zero_thinking=args.relabel_zero_thinking,
    )
    print(json.dumps(manifest["totals"], indent=2))
    print(
        f"Collected corpus -> {args.out_dir} "
        f"(tiers={manifest['quality_tier_counts']}, "
        f"heldout_skipped={manifest['heldout_records_skipped_count']}, "
        f"secrets_scrubbed={manifest['secrets_scrubbed_count']})"
    )
    if "train_splits" in manifest:
        ts = manifest["train_splits"]
        print(
            f"Built train splits ({ts['split_strategy']}) -> "
            f"sft_train={ts['sft_train']}, sft_val={ts['sft_val']}, "
            f"dpo_train={ts['dpo_train']}, dpo_val={ts['dpo_val']} "
            f"(session_overlap={ts['hygiene']['train_val_session_overlap']}, "
            f"prompt_overlap={ts['hygiene']['train_val_prompt_overlap']}, "
            f"heldout_leaks={ts['hygiene']['heldout_leaks']}, "
            f"secrets={ts['hygiene']['secret_pattern_matches']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
