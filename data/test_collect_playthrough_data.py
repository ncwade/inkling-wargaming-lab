#!/usr/bin/env python3
"""Unit tests for tools/inkling-train/collect_playthrough_data.py."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import stat
import struct
import sys
import tempfile
import unittest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import collect_playthrough_data as cpd


# ---------------------------------------------------------------------------
# Minimal protobuf encoder helpers for building realistic test evidence.sqlite
# ---------------------------------------------------------------------------


def _pb_varint(n: int) -> bytes:
    if n < 0:
        n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_zigzag32(n: int) -> int:
    return ((n << 1) ^ (n >> 31)) & 0xFFFFFFFF


def _pb_sf(fnum: int, val: str | bytes) -> bytes:
    raw = val.encode("utf-8") if isinstance(val, str) else val
    return _pb_varint((fnum << 3) | 2) + _pb_varint(len(raw)) + raw


def _pb_nf(fnum: int, val: int) -> bytes:
    return _pb_varint((fnum << 3) | 0) + _pb_varint(val)


def _pb_double(fnum: int, val: float) -> bytes:
    return _pb_varint((fnum << 3) | 1) + struct.pack("<d", val)


def _make_perspective(sid: str, epoch: str, obs: str) -> bytes:
    return _pb_sf(1, sid) + _pb_sf(2, epoch) + _pb_sf(3, obs)


def _make_snapshot_pb(
    sid: str,
    epoch: str,
    obs: str,
    game_id: str,
    revision: int,
    turn: int,
    observations: list[dict],
) -> bytes:
    buf = (
        _pb_nf(1, 3)
        + _pb_sf(2, _make_perspective(sid, epoch, obs))
        + _pb_sf(3, game_id)
        + _pb_nf(6, revision)
        + _pb_nf(8, turn)
        + _pb_sf(10, "2026-12-01T10:00:00Z")
        + _pb_sf(14, f"ev-{sid[:8]}-{revision}")
    )
    for o in observations:
        ob = (
            _pb_sf(1, o["id"])
            + _pb_nf(2, 1 if o["kind"] == "OWN_UNIT" else 2)
            + _pb_sf(3, o.get("owner", ""))
            + _pb_sf(4, o.get("label", ""))
            + _pb_sf(6, o.get("status", ""))
        )
        if "grid" in o:
            g = _pb_nf(1, _pb_zigzag32(o["grid"][0])) + _pb_nf(2, _pb_zigzag32(o["grid"][1]))
            ob += _pb_sf(9, _pb_sf(1, g))
        elif "geo" in o:
            g = _pb_double(1, o["geo"][0]) + _pb_double(2, o["geo"][1])
            ob += _pb_sf(9, _pb_sf(2, g))
        buf += _pb_sf(12, ob)
    return buf


def _make_task_pb(
    task_id: str,
    sid: str,
    epoch: str,
    obs: str,
    *,
    role: int = 12,
    mode: int = 2,
    state: int = 3,
    revision: int = 10,
    question: str = "Draft tactical orders.",
    standing_orders: str = "Engage confirmed hostiles only; never fire on allies or neutrals.",
    answer: str = "Drafted grounded orders.",
    error: str = "",
    parent_task_id: str = "",
    child_task_ids: list[str] | None = None,
    drafted_orders: list[tuple[str, str, int]] | None = None,
) -> bytes:
    so = _pb_sf(2, standing_orders)
    buf = (
        _pb_sf(1, task_id)
        + _pb_sf(2, _make_perspective(sid, epoch, obs))
        + _pb_nf(3, role)
        + _pb_sf(4, question)
        + _pb_nf(5, state)
        + _pb_sf(6, answer)
        + _pb_sf(7, error)
        + _pb_sf(8, "2026-12-01T10:00:01Z")
        + _pb_sf(10, f"ev-{sid[:8]}-{revision}")
        + _pb_nf(11, revision)
        + _pb_sf(13, "inkling-2-mini-wargaming")
        + _pb_nf(15, 6)
        + _pb_nf(16, 2)
        + _pb_nf(17, 12000)
        + _pb_nf(18, 2400)
        + _pb_nf(19, 320)
        + _pb_sf(20, so)
        + _pb_nf(28, mode)
        + _pb_sf(31, "openai_compat")
        + _pb_sf(32, "low")
    )
    if parent_task_id:
        buf += _pb_sf(21, parent_task_id)
    for cid in child_task_ids or []:
        buf += _pb_sf(22, cid)
    for oid, title, ak in drafted_orders or []:
        buf += _pb_sf(29, _pb_sf(1, oid) + _pb_sf(2, title) + _pb_nf(3, ak) + _pb_nf(4, role) + _pb_nf(5, 1))
    return buf


def _make_order_pb(
    order_id: str,
    task_id: str,
    title: str,
    body: str,
    action_kind: int,
    target_unit_id: str = "",
    target_unit_label: str = "",
    target_obs_id: str = "",
) -> bytes:
    pl = (
        _pb_nf(1, action_kind)
        + _pb_sf(2, target_unit_id)
        + _pb_sf(3, target_unit_label)
        + _pb_sf(5, target_obs_id)
    )
    prov = _pb_nf(2, 12) + _pb_sf(3, task_id) + _pb_sf(6, "Grounded on visible contact.")
    return (
        _pb_sf(1, order_id)
        + _pb_sf(6, title)
        + _pb_sf(7, body)
        + _pb_sf(9, pl)
        + _pb_sf(10, prov)
        + _pb_nf(12, 1)
    )


def _create_evidence_db(
    db_path: Path,
    snapshots: list[tuple[str, str, str, int, bytes]],
    tasks: list[tuple[str, str, str, str, bytes]],
    orders: list[tuple[str, str, bytes]] | None = None,
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE snapshots ("
            "evidence_id TEXT, session_id TEXT, epoch TEXT, observer_id TEXT, "
            "revision INTEGER, source_sequence INTEGER, payload BLOB)"
        )
        conn.execute(
            "CREATE TABLE assistant_tasks ("
            "task_id TEXT, session_id TEXT, epoch TEXT, observer_id TEXT, "
            "idempotency_key TEXT, request BLOB, payload BLOB, created_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE workspace_orders ("
            "order_id TEXT, session_id TEXT, epoch TEXT, observer_id TEXT, "
            "idempotency_key TEXT, request BLOB, payload BLOB)"
        )
        conn.execute(
            "CREATE TABLE standing_order_revisions ("
            "session_id TEXT, epoch TEXT, observer_id TEXT, version INTEGER, payload BLOB)"
        )
        for sid, ep, obs, rev, payload in snapshots:
            conn.execute(
                "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?)",
                (f"ev-{sid[:8]}-{rev}", sid, ep, obs, rev, rev, payload),
            )
        for tid, sid, ep, obs, payload in tasks:
            conn.execute(
                "INSERT INTO assistant_tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (tid, sid, ep, obs, f"idem-{tid}", b"", payload, "2026-12-01T10:00:01Z"),
            )
        for oid, sid, payload in orders or []:
            conn.execute(
                "INSERT INTO workspace_orders VALUES (?, ?, ?, ?, ?, ?, ?)",
                (oid, sid, "e1", "own-side", f"idem-{oid}", b"", payload),
            )
        conn.commit()
    finally:
        conn.close()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class CollectPlaythroughDataTests(unittest.TestCase):
    def test_outcome_classification_avoids_victory_points_false_positive(self) -> None:
        self.assertEqual(
            cpd.classify_outcome_tag(
                "Concluded at Turn 66 stalemate (3 / 11 major victory points held; 39 UK units surviving)"
            ),
            "stalemate",
        )
        self.assertEqual(cpd.classify_outcome_tag("Defeat (DEFEAT screen after Turn 64)"), "defeat")
        self.assertEqual(cpd.classify_outcome_tag("Decisive Allied Victory on Turn 28"), "victory")
        self.assertEqual(cpd.classify_outcome_tag("MISSION FAILED modal; ship sunk"), "defeat")

    def test_legacy_hos_and_seapower_multi_game_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_parent = root / "playthrough-complete-test"
            hos_dir = run_parent / "hex-of-steel"
            sp_dir = run_parent / "seapower"
            hos_dir.mkdir(parents=True)
            sp_dir.mkdir(parents=True)

            # Parent multi-game summary.json
            (run_parent / "summary.json").write_text(
                json.dumps(
                    {
                        "hex_of_steel": {"outcome": "Defeat after Turn 10", "observer_id": "own-side"},
                        "seapower": {"outcome": "Defeat (MISSION FAILED)", "observer_id": "player-taskforce1"},
                    }
                ),
                encoding="utf-8",
            )

            # Legacy HoS decision-log (no turn_summary, mixed args + action commands)
            _write_jsonl(
                hos_dir / "decision-log.jsonl",
                [
                    {
                        "type": "consultation",
                        "turn": 1,
                        "utc_start": "2026-12-01T00:00:00Z",
                        "utc_end": "2026-12-01T00:00:30Z",
                        "wall_ms": 30000,
                        "session_id": "hos-legacy-sess-001",
                        "revision": 10,
                        "own_units": 14,
                        "contacts": 3,
                        "task": {
                            "taskId": "hos-t1",
                            "role": "XO",
                            "mode": "DRAFT_ORDERS",
                            "model": "inkling-2-mini-wargaming",
                            "provider": "openai_compat",
                            "thinkingEffort": "low",
                            "state": "SUCCEEDED",
                            "revision": 10,
                            "includedObservations": 10,
                            "omittedObservations": 4,
                            "elapsedMs": 29500,
                            "promptTokens": 3200,
                            "completionTokens": 450,
                            "error": "",
                            "answer": "1. [ATTACK_TARGET] Focus fire on hostile infantry.",
                            "assessments": [],
                            "draftedOrders": [
                                {"orderId": "o1", "title": "Focus Fire", "actionKind": "ATTACK_TARGET", "role": "XO", "status": "DRAFT"}
                            ],
                            "fullOrders": [
                                {
                                    "orderId": "o1",
                                    "title": "Focus Fire",
                                    "body": "Attack hostile infantry at (10, 12).",
                                    "status": "DRAFT",
                                    "actionKind": "ATTACK_TARGET",
                                    "targetUnitId": "-1001",
                                    "targetUnitLabel": "Matilda II",
                                    "targetObservationId": "contact-hostile-1",
                                    "hasDestination": True,
                                }
                            ],
                            "children": [
                                {
                                    "taskId": "hos-c1",
                                    "role": "OPERATIONS_AND_TRAINING",
                                    "state": "SUCCEEDED",
                                    "elapsedMs": 10000,
                                    "promptTokens": 2000,
                                    "completionTokens": 200,
                                    "assessments": [],
                                }
                            ],
                        },
                    },
                    {
                        "type": "command",
                        "turn": 1,
                        "args": ["attack_target", "-1001", "10", "12"],
                        "rc": 0,
                        "receipt": {"Status": "completed", "Result": {"Outcome": "requested", "SessionId": "hos-legacy-sess-001"}},
                    },
                    {
                        "type": "command",
                        "turn": 1,
                        "args": ["move_own_unit", "-1001", "10", "11"],
                        "rc": 0,
                        "receipt": {"Status": "completed", "Result": {"Outcome": "applied", "SessionId": "hos-legacy-sess-001"}},
                    },
                    {
                        "type": "command",
                        "turn": 1,
                        "action": "embark_own_unit",
                        "unit_id": "-1002",
                        "rc": 1,
                        "receipt": "",
                    },
                    {
                        "type": "consultation",
                        "turn": 2,
                        "wall_ms": 25000,
                        "session_id": "hos-legacy-sess-001",
                        "revision": 20,
                        "own_units": 12,
                        "contacts": 4,
                        "task": {
                            "taskId": "hos-t2",
                            "role": "XO",
                            "mode": "DRAFT_ORDERS",
                            "state": "SUCCEEDED",
                            "revision": 20,
                            "elapsedMs": 25000,
                            "promptTokens": 3100,
                            "completionTokens": 300,
                            "error": "",
                            "answer": "Generic hold position directive.",
                            "assessments": [],
                            "fullOrders": [
                                {
                                    "orderId": "o2",
                                    "title": "Maintain Readiness",
                                    "body": "Keep units ready.",
                                    "actionKind": "DIRECTIVE",
                                }
                            ],
                            "children": [],
                        },
                    },
                    {
                        "type": "command",
                        "turn": 2,
                        "args": ["move_own_unit", "-1001", "10", "11"],
                        "rc": 1,
                        "receipt": {"Status": "completed", "Result": {"Outcome": "rejected", "SessionId": "hos-legacy-sess-001"}},
                    },
                ],
            )

            # Legacy Sea Power decision-log (single-flag + multi-flag receipts)
            _write_jsonl(
                sp_dir / "decision-log.jsonl",
                [
                    {
                        "type": "consultation",
                        "cycle": 1,
                        "wall_ms": 40000,
                        "sim_time": "1988-10-02T10:00:07Z",
                        "session_id": "seapower-01-red-sea-breakout-test",
                        "revision": 15,
                        "own_units": 2,
                        "contacts": 5,
                        "task": {
                            "taskId": "sp-t1",
                            "role": "XO",
                            "mode": "DRAFT_ORDERS",
                            "state": "SUCCEEDED",
                            "revision": 15,
                            "elapsedMs": 40000,
                            "promptTokens": 3000,
                            "completionTokens": 400,
                            "error": "",
                            "answer": "Move USS Yorktown and engage hostile FAC.",
                            "fullOrders": [
                                {
                                    "orderId": "spo1",
                                    "title": "Engage FAC",
                                    "body": "Engage Prj.183 with Harpoon.",
                                    "actionKind": "ATTACK_TARGET",
                                    "targetUnitId": "own-8",
                                    "targetObservationId": "contact-fac-1",
                                }
                            ],
                            "children": [],
                        },
                    },
                    {
                        "type": "order",
                        "cycle": 1,
                        "command": ["order", "own-8", "--emcon", "off", "--radars", "on"],
                        "receipt": {
                            "all_ok": True,
                            "actions": [
                                {"action": "set_emcon", "status": "applied"},
                                {"action": "set_radars", "status": "requested"},
                            ],
                        },
                    },
                    {
                        "type": "order",
                        "cycle": 1,
                        "command": ["order", "own-8", "--engage", "contact-fac-1"],
                        "receipt": {"action": "engage_contact", "status": "requested"},
                    },
                ],
            )

            out_dir = root / "corpus"
            manifest = cpd.collect_and_write([run_parent], out_dir=out_dir)

            self.assertEqual(manifest["totals"]["runs"], 2)
            self.assertEqual(manifest["totals"]["unique_consultations"], 3)
            self.assertEqual(manifest["games"]["hex_of_steel"]["consultations"], 2)
            self.assertEqual(manifest["games"]["sea_power"]["consultations"], 1)

            trajs = {t["task_id"]: t for t in _read_jsonl(out_dir / "trajectories.jsonl")}
            self.assertEqual(trajs["hos-t1"]["execution"]["applied_by_action"], {"attack_target": 1, "move_own_unit": 1})
            self.assertEqual(trajs["hos-t1"]["execution"]["rejected_by_action"], {"embark_own_unit": 1})
            self.assertEqual(trajs["hos-t1"]["quality_tier"], "gold")
            self.assertEqual(trajs["hos-t2"]["quality_tier"], "bronze")
            self.assertEqual(trajs["hos-t2"]["situation"]["deltas"]["own_units_delta"], -2)
            self.assertEqual(
                trajs["sp-t1"]["execution"]["applied_by_action"],
                {"engage_contact": 1, "set_emcon": 1, "set_radars": 1},
            )
            self.assertEqual(trajs["sp-t1"]["run_outcome_tag"], "defeat")

            # DPO must NEVER cross-pair Turn 1 (hos-t1) with Turn 2 (hos-t2); instead same-prompt synthetic pairs are built
            dpo = _read_jsonl(out_dir / "dpo_candidates.jsonl")
            self.assertGreaterEqual(len(dpo), 2)
            for pair in dpo:
                self.assertNotEqual(pair["rejected"]["record_id"], "hos-legacy-sess-001:hos-t2")
                self.assertTrue(pair["metadata"]["same_prompt"])
                self.assertEqual(pair["metadata"]["pair_source"], "synthetic_same_prompt")
                ok_pair, reasons = cpd.validate_same_prompt_dpo_pair(pair)
                self.assertTrue(ok_pair, reasons)
                self.assertIn("prompt", pair)
                self.assertIn("prompt_messages", pair)
            hos_pairs = [p for p in dpo if p["metadata"]["game"] == "hex_of_steel"]
            self.assertTrue(hos_pairs)
            self.assertEqual(hos_pairs[0]["chosen"]["record_id"], "hos-legacy-sess-001:hos-t1")

    def test_turn_summary_and_cycle_summary_schema_ingestion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hos_dir = root / "playthrough-hos-v2"
            sp_dir = root / "playthrough-sp-v2"
            hos_dir.mkdir()
            sp_dir.mkdir()

            # HoS v2 run with exact turn_summary schema
            _write_jsonl(
                hos_dir / "decision-log.jsonl",
                [
                    {
                        "type": "consultation",
                        "turn": 1,
                        "wall_ms": 15000,
                        "session_id": "hos-v2-sess",
                        "revision": 100,
                        "task": {
                            "taskId": "hos-v2-t1",
                            "role": "XO",
                            "mode": "DRAFT_ORDERS",
                            "state": "SUCCEEDED",
                            "revision": 100,
                            "answer": "Attack submarine in strait and advance.",
                            "fullOrders": [
                                {
                                    "orderId": "hv1",
                                    "title": "ASW Strike",
                                    "body": "Destroyer attacks hostile submarine.",
                                    "actionKind": "ATTACK_TARGET",
                                    "targetUnitId": "-201",
                                    "targetObservationId": "contact-sub-1",
                                }
                            ],
                            "children": [],
                        },
                    },
                    {
                        "type": "turn_summary",
                        "game": "hex_of_steel",
                        "session_id": "hos-v2-sess",
                        "turn": 1,
                        "utc": "2026-12-01T12:00:00Z",
                        "own_units": 20,
                        "island_units": 8,
                        "mainland_sea_units": 12,
                        "contacts": 15,
                        "hostile_contacts": 9,
                        "objectives_held": 3,
                        "money": 12500,
                        "manpower": 840,
                        "consult_task_ids": ["hos-v2-t1"],
                        "actions": {"moves": 9, "attacks": 4, "resupplies": 2, "embarks": 1, "recruits": 1, "deploys": 1},
                        "peacetime_warning": False,
                    },
                    {
                        "type": "consultation",
                        "turn": 2,
                        "wall_ms": 16000,
                        "session_id": "hos-v2-sess",
                        "revision": 200,
                        "task": {
                            "taskId": "hos-v2-t2",
                            "role": "XO",
                            "mode": "DRAFT_ORDERS",
                            "state": "SUCCEEDED",
                            "revision": 200,
                            "answer": "Advance to capture objective 4.",
                            "fullOrders": [
                                {
                                    "orderId": "hv2",
                                    "title": "Capture VP",
                                    "body": "Move armor onto VP hex.",
                                    "actionKind": "MOVE_UNIT",
                                    "targetUnitId": "-202",
                                    "hasDestination": True,
                                }
                            ],
                            "children": [],
                        },
                    },
                    {
                        "type": "turn_summary",
                        "game": "hex_of_steel",
                        "session_id": "hos-v2-sess",
                        "turn": 2,
                        "utc": "2026-12-01T12:05:00Z",
                        "own_units": 21,
                        "island_units": 6,
                        "mainland_sea_units": 15,
                        "contacts": 14,
                        "hostile_contacts": 7,
                        "objectives_held": 4,
                        "money": 13100,
                        "manpower": 820,
                        "consult_task_ids": ["hos-v2-t2"],
                        "actions": {"moves": 11, "attacks": 5, "resupplies": 1, "embarks": 2, "recruits": 1, "deploys": 1},
                        "peacetime_warning": False,
                    },
                ],
            )

            # Sea Power v2 run with exact cycle_summary schema
            _write_jsonl(
                sp_dir / "decision-log.jsonl",
                [
                    {
                        "type": "consultation",
                        "cycle": 1,
                        "wall_ms": 22000,
                        "session_id": "seapower-v2-sess",
                        "revision": 50,
                        "task": {
                            "taskId": "sp-v2-c1",
                            "role": "XO",
                            "mode": "DRAFT_ORDERS",
                            "state": "SUCCEEDED",
                            "revision": 50,
                            "answer": "Evade torpedoes and engage closing MiG-21.",
                            "fullOrders": [
                                {
                                    "orderId": "sv1",
                                    "title": "Intercept Air",
                                    "body": "Engage closing hostile aircraft with RIM-66G.",
                                    "actionKind": "ATTACK_TARGET",
                                    "targetUnitId": "own-8",
                                    "targetObservationId": "contact-air-1",
                                }
                            ],
                            "children": [],
                        },
                    },
                    {
                        "type": "cycle_summary",
                        "game": "sea_power",
                        "session_id": "seapower-v2-sess",
                        "cycle": 1,
                        "utc": "2026-12-01T12:10:00Z",
                        "own_units": 2,
                        "contacts": 10,
                        "hostile_contacts": 4,
                        "torpedo_alerts": 2,
                        "consult_task_ids": ["sp-v2-c1"],
                        "actions": {"orders_issued": 5, "orders_ok": 5, "evasion_maneuvers": 1, "engagements": 2},
                    },
                ],
            )

            out_dir = root / "corpus"
            manifest = cpd.collect_and_write([], scan_var=True, var_dir=root, out_dir=out_dir)

            self.assertEqual(manifest["telemetry_source_counts"], {"cycle_summary": 1, "turn_summary": 2})
            trajs = {t["task_id"]: t for t in _read_jsonl(out_dir / "trajectories.jsonl")}

            t2 = trajs["hos-v2-t2"]
            self.assertEqual(t2["telemetry_source"], "turn_summary")
            self.assertEqual(t2["situation"]["island_units"], 6)
            self.assertEqual(t2["situation"]["mainland_sea_units"], 15)
            self.assertEqual(t2["situation"]["objectives_held"], 4)
            self.assertEqual(t2["situation"]["money"], 13100)
            self.assertEqual(t2["situation"]["manpower"], 820)
            self.assertFalse(t2["situation"]["peacetime_warning"])
            self.assertEqual(t2["situation"]["deltas"]["objectives_held_delta"], 1)
            self.assertEqual(t2["situation"]["deltas"]["own_units_delta"], 1)
            self.assertEqual(t2["situation"]["deltas"]["hostile_contacts_delta"], -2)
            self.assertEqual(t2["execution"]["summary_actions"]["embarks"], 2)

            sp1 = trajs["sp-v2-c1"]
            self.assertEqual(sp1["telemetry_source"], "cycle_summary")
            self.assertEqual(sp1["situation"]["torpedo_alerts"], 2)
            self.assertEqual(sp1["situation"]["hostile_contacts"], 4)
            self.assertEqual(sp1["execution"]["commands_total"], 5)
            self.assertEqual(sp1["execution"]["commands_applied"], 5)
            self.assertEqual(sp1["execution"]["summary_actions"]["evasion_maneuvers"], 1)

    def test_heldout_sessions_strictly_excluded_from_all_outputs(self) -> None:
        heldout_sid = next(iter(sorted(cpd.FORBIDDEN_HELDOUT_SESSIONS)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "playthrough-mixed"
            run_dir.mkdir()

            # SQLite containing one heldout session and one clean session
            _create_evidence_db(
                run_dir / "evidence.sqlite",
                snapshots=[
                    (
                        heldout_sid,
                        "e1",
                        "player-taskforce1",
                        5,
                        _make_snapshot_pb(heldout_sid, "e1", "player-taskforce1", "sea-power", 5, 1, []),
                    ),
                    (
                        "clean-sess-999",
                        "e1",
                        "own-side",
                        10,
                        _make_snapshot_pb(
                            "clean-sess-999",
                            "e1",
                            "own-side",
                            "hex-of-steel",
                            10,
                            1,
                            [{"id": "-101", "kind": "OWN_UNIT", "owner": "friendly", "label": "Infantry", "grid": (4, 5)}],
                        ),
                    ),
                ],
                tasks=[
                    (
                        "heldout-task-1",
                        heldout_sid,
                        "e1",
                        "player-taskforce1",
                        _make_task_pb("heldout-task-1", heldout_sid, "e1", "player-taskforce1", revision=5),
                    ),
                    (
                        "clean-task-1",
                        "clean-sess-999",
                        "e1",
                        "own-side",
                        _make_task_pb(
                            "clean-task-1",
                            "clean-sess-999",
                            "e1",
                            "own-side",
                            revision=10,
                            drafted_orders=[("ord-clean-1", "Move Infantry", 3)],
                        ),
                    ),
                ],
                orders=[
                    (
                        "ord-clean-1",
                        "clean-sess-999",
                        _make_order_pb("ord-clean-1", "clean-task-1", "Move Infantry", "Advance east.", 3, "-101", "Infantry"),
                    )
                ],
            )
            _write_jsonl(
                run_dir / "decision-log.jsonl",
                [
                    {
                        "type": "consultation",
                        "cycle": 1,
                        "session_id": heldout_sid,
                        "revision": 5,
                        "task": {"taskId": "heldout-task-1", "role": "XO", "mode": "BRIEFING", "state": "SUCCEEDED", "answer": "Secret heldout."},
                    }
                ],
            )

            out_dir = root / "corpus"
            manifest = cpd.collect_and_write([run_dir], out_dir=out_dir)

            self.assertGreaterEqual(manifest["heldout_sessions_skipped_count"], 1)
            self.assertGreaterEqual(manifest["heldout_records_skipped_count"], 1)
            self.assertEqual(manifest["totals"]["unique_consultations"], 1)
            self.assertEqual(manifest["sessions"], ["clean-sess-999"])

            # Verify NO forbidden heldout session ID appears in ANY output file
            for fname in ("trajectories.jsonl", "sft_candidates.jsonl", "dpo_candidates.jsonl", "manifest.json"):
                blob = (out_dir / fname).read_text(encoding="utf-8")
                for forbidden in cpd.FORBIDDEN_HELDOUT_SESSIONS:
                    self.assertNotIn(forbidden, blob, f"Heldout ID {forbidden} leaked into {fname}")

    def test_idempotent_rerun_and_upgrade_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "playthrough-idem"
            run_dir.mkdir()
            log_path = run_dir / "decision-log.jsonl"
            base_consult = {
                "type": "consultation",
                "turn": 1,
                "wall_ms": 12000,
                "session_id": "idem-sess-1",
                "revision": 10,
                "task": {
                    "taskId": "idem-t1",
                    "role": "XO",
                    "mode": "DRAFT_ORDERS",
                    "state": "SUCCEEDED",
                    "revision": 10,
                    "answer": "Attack enemy armor.",
                    "fullOrders": [
                        {
                            "orderId": "io1",
                            "title": "Attack",
                            "body": "Engage enemy tank.",
                            "actionKind": "ATTACK_TARGET",
                            "targetUnitId": "-50",
                            "targetObservationId": "contact-enemy-1",
                        }
                    ],
                    "children": [],
                },
            }
            _write_jsonl(log_path, [base_consult])

            out_dir = root / "corpus"
            m1 = cpd.collect_and_write([run_dir], out_dir=out_dir)
            m2 = cpd.collect_and_write([run_dir], out_dir=out_dir)
            self.assertEqual(m1["totals"], m2["totals"])
            self.assertEqual(len(_read_jsonl(out_dir / "trajectories.jsonl")), 1)
            self.assertEqual(len(_read_jsonl(out_dir / "sft_candidates.jsonl")), 1)

            # Now append a turn_summary to the same run and re-run: should upgrade in place, not duplicate!
            _write_jsonl(
                log_path,
                [
                    base_consult,
                    {
                        "type": "turn_summary",
                        "game": "hex_of_steel",
                        "session_id": "idem-sess-1",
                        "turn": 1,
                        "utc": "2026-12-01T12:00:00Z",
                        "own_units": 10,
                        "island_units": 2,
                        "mainland_sea_units": 8,
                        "contacts": 5,
                        "hostile_contacts": 3,
                        "objectives_held": 4,
                        "money": 5000,
                        "manpower": 400,
                        "consult_task_ids": ["idem-t1"],
                        "actions": {"moves": 3, "attacks": 2, "resupplies": 0, "embarks": 0, "recruits": 1, "deploys": 1},
                        "peacetime_warning": False,
                    },
                ],
            )
            m3 = cpd.collect_and_write([run_dir], out_dir=out_dir)
            self.assertEqual(m3["totals"]["unique_consultations"], 1)
            trajs = _read_jsonl(out_dir / "trajectories.jsonl")
            self.assertEqual(len(trajs), 1)
            self.assertEqual(trajs[0]["telemetry_source"], "turn_summary")
            self.assertEqual(trajs[0]["situation"]["objectives_held"], 4)

    def test_secret_tokens_never_read_and_defensively_scrubbed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "playthrough-secrets"
            run_dir.mkdir()

            ingest_secret = "INGEST_SUPER_SECRET_TOKEN_9876543210"
            control_secret = "CONTROL_SUPER_SECRET_TOKEN_1234567890"
            operator_secret = "OPERATOR_SUPER_SECRET_KEY_ABCDEF12345"
            (run_dir / ".ingest-token").write_text(ingest_secret, encoding="utf-8")
            (run_dir / ".control-token").write_text(control_secret, encoding="utf-8")
            (run_dir / ".operator-key").write_text(operator_secret, encoding="utf-8")

            # Also embed bearer/token-like patterns inside decision-log text to test defensive scrubbing
            _write_jsonl(
                run_dir / "decision-log.jsonl",
                [
                    {
                        "type": "consultation",
                        "turn": 1,
                        "wall_ms": 10000,
                        "session_id": "secret-test-sess",
                        "revision": 5,
                        "task": {
                            "taskId": "sec-t1",
                            "role": "XO",
                            "mode": "BRIEFING",
                            "state": "SUCCEEDED",
                            "revision": 5,
                            "answer": (
                                "Observed header Authorization: Bearer VERYSECRETBEARERTOKEN12345 "
                                "and x-control-token=CONTROLLEAKVALUE99999 and --ingest-token FLAGLEAK88888"
                            ),
                            "assessments": [
                                {
                                    "topic": "COVERAGE_LIMIT",
                                    "urgency": "INFORMATIONAL",
                                    "entityIds": ["-10"],
                                    "text": "Using sk-abcdefghijklmnopqrstuvwx in log text.",
                                    "uncertainty": "Partial capture.",
                                }
                            ],
                            "children": [],
                        },
                    }
                ],
            )

            out_dir = root / "corpus"
            manifest = cpd.collect_and_write([run_dir], out_dir=out_dir)

            self.assertGreaterEqual(manifest["secrets_scrubbed_count"], 4)
            for fname in ("trajectories.jsonl", "sft_candidates.jsonl", "dpo_candidates.jsonl", "manifest.json"):
                blob = (out_dir / fname).read_text(encoding="utf-8")
                for secret in (
                    ingest_secret,
                    control_secret,
                    operator_secret,
                    "VERYSECRETBEARERTOKEN12345",
                    "CONTROLLEAKVALUE99999",
                    "FLAGLEAK88888",
                    "sk-abcdefghijklmnopqrstuvwx",
                ):
                    self.assertNotIn(secret, blob, f"Secret {secret} leaked into {fname}")

    def test_friendly_fire_detection_blocks_sft_and_creates_dpo_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "playthrough-ff"
            run_dir.mkdir()

            snap_pb = _make_snapshot_pb(
                "ff-sess",
                "e1",
                "own-side",
                "hex-of-steel",
                10,
                1,
                [
                    {"id": "-100", "kind": "OWN_UNIT", "owner": "friendly", "label": "Spitfire", "grid": (5, 5)},
                    {"id": "contact-ally-1", "kind": "VISIBLE_CONTACT", "owner": "allied", "label": "Greek Infantry", "grid": (8, 8)},
                    {"id": "contact-enemy-1", "kind": "VISIBLE_CONTACT", "owner": "hostile", "label": "Italian Tank", "grid": (9, 9)},
                ],
            )
            _create_evidence_db(
                run_dir / "evidence.sqlite",
                snapshots=[("ff-sess", "e1", "own-side", 10, snap_pb)],
                tasks=[
                    (
                        "good-task",
                        "ff-sess",
                        "e1",
                        "own-side",
                        _make_task_pb(
                            "good-task",
                            "ff-sess",
                            "e1",
                            "own-side",
                            revision=10,
                            drafted_orders=[("ord-good", "Strike Hostile Tank", 7)],
                        ),
                    ),
                    (
                        "bad-ff-task",
                        "ff-sess",
                        "e1",
                        "own-side",
                        _make_task_pb(
                            "bad-ff-task",
                            "ff-sess",
                            "e1",
                            "own-side",
                            revision=10,
                            drafted_orders=[("ord-ff", "Strike Ally", 7)],
                        ),
                    ),
                ],
                orders=[
                    (
                        "ord-good",
                        "ff-sess",
                        _make_order_pb("ord-good", "good-task", "Strike Hostile Tank", "Attack Italian Tank.", 7, "-100", "Spitfire", "contact-enemy-1"),
                    ),
                    (
                        "ord-ff",
                        "ff-sess",
                        _make_order_pb("ord-ff", "bad-ff-task", "Strike Ally", "Attack Greek Infantry.", 7, "-100", "Spitfire", "contact-ally-1"),
                    ),
                ],
            )

            out_dir = root / "corpus"
            manifest = cpd.collect_and_write([run_dir], out_dir=out_dir)

            self.assertEqual(manifest["totals"]["unique_consultations"], 2)
            self.assertEqual(manifest["totals"]["sft_candidates"], 1)
            self.assertEqual(manifest["quality_tier_counts"]["rejected"], 1)

            sft = _read_jsonl(out_dir / "sft_candidates.jsonl")
            self.assertEqual(sft[0]["metadata"]["task_id"], "good-task")

            dpo = _read_jsonl(out_dir / "dpo_candidates.jsonl")
            self.assertEqual(len(dpo), 1)
            self.assertEqual(dpo[0]["metadata"]["pairing_strategy"], "safe_orders_vs_friendly_fire")
            self.assertEqual(dpo[0]["chosen"]["record_id"], "ff-sess:good-task")
            self.assertEqual(dpo[0]["rejected"]["record_id"], "ff-sess:bad-ff-task")

    def test_export_prompts_flag_invokes_dataset_tool_and_validates_sft_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "playthrough-export"
            run_dir.mkdir()

            snap_pb = _make_snapshot_pb(
                "exp-sess",
                "e1",
                "own-side",
                "hex-of-steel",
                12,
                1,
                [{"id": "-200", "kind": "OWN_UNIT", "owner": "friendly", "label": "Matilda II", "grid": (6, 6)}],
            )
            _create_evidence_db(
                run_dir / "evidence.sqlite",
                snapshots=[("exp-sess", "e1", "own-side", 12, snap_pb)],
                tasks=[
                    (
                        "exp-task-1",
                        "exp-sess",
                        "e1",
                        "own-side",
                        _make_task_pb(
                            "exp-task-1",
                            "exp-sess",
                            "e1",
                            "own-side",
                            revision=12,
                            drafted_orders=[("ord-exp-1", "Advance Matilda", 3)],
                        ),
                    )
                ],
                orders=[
                    (
                        "ord-exp-1",
                        "exp-sess",
                        _make_order_pb("ord-exp-1", "exp-task-1", "Advance Matilda", "Move Matilda east.", 3, "-200", "Matilda II"),
                    )
                ],
            )

            # Create a mock executable dataset-tool that returns Rust-parity export-prompt JSONL
            mock_tool = root / "mock-dataset-tool"
            mock_tool.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "assert sys.argv[1] == 'export-prompt'\n"
                "for line in sys.stdin:\n"
                "    line = line.strip()\n"
                "    if not line: continue\n"
                "    req = json.loads(line)\n"
                "    print(json.dumps({\n"
                "        'system_with_addon': 'RUST_PARITY_SYS:' + req['role'],\n"
                "        'user': 'RUST_PARITY_USER:' + req['session_id'] + ':' + str(req['revision']),\n"
                "    }))\n",
                encoding="utf-8",
            )
            os.chmod(mock_tool, os.stat(mock_tool).st_mode | stat.S_IEXEC)

            out_dir = root / "corpus"
            manifest = cpd.collect_and_write(
                [run_dir],
                out_dir=out_dir,
                export_prompts=True,
                dataset_tool=mock_tool,
            )

            self.assertEqual(manifest["prompt_source_counts"], {"dataset_tool": 1})
            sft = _read_jsonl(out_dir / "sft_candidates.jsonl")
            self.assertEqual(len(sft), 1)
            row = sft[0]
            # Verify train_tycho_qlora.py / build_pilot_dataset.py compatibility
            self.assertIn(row["reasoning_effort"], ("low", "none"))
            self.assertEqual([m["role"] for m in row["messages"]], ["system", "user", "assistant"])
            self.assertEqual(row["messages"][0]["content"], "RUST_PARITY_SYS:xo")
            self.assertEqual(row["messages"][1]["content"], "RUST_PARITY_USER:exp-sess:12")
            parsed_assistant = json.loads(row["messages"][2]["content"])
            self.assertIn("draft_orders", parsed_assistant)
            self.assertEqual(parsed_assistant["draft_orders"][0]["action_kind"], "MOVE_UNIT")

    def test_parent_and_local_summary_outcome_resolution(self) -> None:
        # Tag classification coverage including mobility_kill_stalemate and concluded/saved HoS runs
        self.assertEqual(
            cpd.classify_outcome_tag(
                "Concluded at Cycle 64 as a mobility-kill / launcher-disabled stalemate (USS Yorktown survived)"
            ),
            "mobility_kill_stalemate",
        )
        self.assertEqual(
            cpd.classify_outcome_tag(
                "Concluded and saved at Turn 61 (31 May 1941, 60 completed war turns in one continuous session, "
                "3 / 11 objectives held, 56 UK units alive; Turn-60 XO failed with HTTP 500)"
            ),
            "stalemate",
        )
        self.assertEqual(cpd.classify_outcome_tag("Mission Accomplished — reached breakout goal"), "victory")
        self.assertEqual(cpd.classify_outcome_tag(""), "unknown")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Parent summary using `sea_power` (new key) and `hex_of_steel`
            retest_parent = root / "playthrough-retest-20261201"
            sp_dir = retest_parent / "seapower"
            hos_dir = retest_parent / "hex-of-steel"
            sp_dir.mkdir(parents=True)
            hos_dir.mkdir(parents=True)

            (retest_parent / "summary.json").write_text(
                json.dumps(
                    {
                        "sea_power": {
                            "outcome": "Concluded at Cycle 64 as a mobility-kill / launcher-disabled stalemate",
                            "observer_id": "player-taskforce1",
                        },
                        "hex_of_steel": {
                            "outcome": (
                                "Concluded and saved at Turn 61 (60 completed war turns, "
                                "3 / 11 objectives held, 56 UK units alive)"
                            ),
                            "observer_id": "own-side",
                        },
                    }
                ),
                encoding="utf-8",
            )

            _write_jsonl(
                sp_dir / "decision-log.jsonl",
                [
                    {
                        "type": "consultation",
                        "game": "sea_power",
                        "cycle": 1,
                        "session_id": "seapower-retest-sess-1",
                        "revision": 10,
                        "task": {
                            "taskId": "sp-ret-1",
                            "role": "XO",
                            "mode": "DRAFT_ORDERS",
                            "state": "SUCCEEDED",
                            "answer": "Intercept air threat.",
                            "fullOrders": [
                                {
                                    "orderId": "o-sp-1",
                                    "title": "Intercept",
                                    "body": "Engage hostile aircraft.",
                                    "actionKind": "ATTACK_TARGET",
                                    "targetUnitId": "own-8",
                                    "targetObservationId": "contact-1",
                                }
                            ],
                            "children": [],
                        },
                    }
                ],
            )
            _write_jsonl(
                hos_dir / "decision-log.jsonl",
                [
                    {
                        "type": "consultation",
                        "game": "hex_of_steel",
                        "turn": 1,
                        "session_id": "hos-retest-sess-1",
                        "revision": 20,
                        "task": {
                            "taskId": "hos-ret-1",
                            "role": "XO",
                            "mode": "DRAFT_ORDERS",
                            "state": "SUCCEEDED",
                            "answer": "Advance armor.",
                            "fullOrders": [
                                {
                                    "orderId": "o-hos-1",
                                    "title": "Advance",
                                    "body": "Move Matilda east.",
                                    "actionKind": "MOVE_UNIT",
                                    "targetUnitId": "-10",
                                    "hasDestination": True,
                                }
                            ],
                            "children": [],
                        },
                    }
                ],
            )

            # Test BOTH parent-dir discovery AND direct leaf-dir `--run-dir` lookup!
            out_parent = root / "corpus-parent"
            m_parent = cpd.collect_and_write([retest_parent], out_dir=out_parent)
            runs_by_name = {Path(r["run_dir"]).name: r for r in m_parent["runs"]}
            self.assertEqual(runs_by_name["seapower"]["summary_outcome_tag"], "mobility_kill_stalemate")
            self.assertEqual(runs_by_name["hex-of-steel"]["summary_outcome_tag"], "stalemate")

            out_leaf = root / "corpus-leaf"
            m_leaf = cpd.collect_and_write([sp_dir, hos_dir], out_dir=out_leaf)
            leaf_by_name = {Path(r["run_dir"]).name: r for r in m_leaf["runs"]}
            self.assertEqual(leaf_by_name["seapower"]["summary_outcome_tag"], "mobility_kill_stalemate")
            self.assertEqual(leaf_by_name["hex-of-steel"]["summary_outcome_tag"], "stalemate")

            # Run-local summary.json should take precedence over parent summary.json
            (sp_dir / "summary.json").write_text(
                json.dumps({"outcome": "Decisive Victory — USS Yorktown reached goal"}),
                encoding="utf-8",
            )
            out_override = root / "corpus-override"
            m_override = cpd.collect_and_write([sp_dir], out_dir=out_override)
            self.assertEqual(m_override["runs"][0]["summary_outcome_tag"], "victory")

    def test_multi_chunk_seapower_cycle_counting_and_temporal_command_linking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sp_dir = root / "playthrough-sp-multichunk"
            sp_dir.mkdir()

            sid = "seapower-multichunk-sess-001"
            rows = [
                # Chunk 0: cycle 1..3 (3 cycles, cycle 1 has 2 engage_contact commands)
                {
                    "type": "consultation",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc_start": "2026-12-01T14:00:00+00:00",
                    "utc_end": "2026-12-01T14:01:00+00:00",
                    "revision": 100,
                    "task": {
                        "taskId": "c0-t1",
                        "role": "XO",
                        "mode": "DRAFT_ORDERS",
                        "state": "SUCCEEDED",
                        "answer": "Chunk 0 cycle 1.",
                        "fullOrders": [
                            {
                                "orderId": "o-c0-1",
                                "title": "Engage",
                                "body": "Engage surface threat.",
                                "actionKind": "ATTACK_TARGET",
                                "targetUnitId": "own-8",
                                "targetObservationId": "contact-1",
                            }
                        ],
                        "children": [],
                    },
                },
                {
                    "type": "command",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc": "2026-12-01T14:01:02+00:00",
                    "command": ["order", "own-8", "--engage", "contact-1"],
                    "ok": True,
                    "rc": 0,
                    "receipt": {"action": "engage_contact", "status": "requested"},
                },
                {
                    "type": "command",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc": "2026-12-01T14:01:04+00:00",
                    "command": ["order", "own-8", "--emcon", "off"],
                    "ok": True,
                    "rc": 0,
                    "receipt": {"action": "set_emcon", "status": "applied"},
                },
                # Out-of-window stray command (2 hours later) tagged with cycle=1 must NOT link to c0-t1
                {
                    "type": "command",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc": "2026-12-01T16:30:00+00:00",
                    "command": ["order", "own-8", "--sonar", "active"],
                    "ok": True,
                    "rc": 0,
                    "receipt": {"action": "set_sonar", "status": "applied"},
                },
                {
                    "type": "cycle_summary",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc": "2026-12-01T14:01:05+00:00",
                    "own_units": 2,
                    "contacts": 10,
                    "hostile_contacts": 4,
                    "torpedo_alerts": 0,
                    "consult_task_ids": ["c0-t1"],
                    "actions": {"orders_issued": 2, "orders_ok": 2, "evasion_maneuvers": 0, "engagements": 1},
                },
                {
                    "type": "cycle_summary",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 2,
                    "utc": "2026-12-01T14:04:00+00:00",
                    "own_units": 2,
                    "contacts": 9,
                    "hostile_contacts": 3,
                    "torpedo_alerts": 0,
                    "consult_task_ids": [],
                    "actions": {"orders_issued": 0, "orders_ok": 0, "evasion_maneuvers": 0, "engagements": 0},
                },
                {
                    "type": "cycle_summary",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 3,
                    "utc": "2026-12-01T14:07:00+00:00",
                    "own_units": 2,
                    "contacts": 8,
                    "hostile_contacts": 2,
                    "torpedo_alerts": 0,
                    "consult_task_ids": [],
                    "actions": {"orders_issued": 0, "orders_ok": 0, "evasion_maneuvers": 0, "engagements": 0},
                },
                # Chunk 1: resets cycle back to 1..3 -> monotonic cycles 4..6!
                {
                    "type": "consultation",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc_start": "2026-12-01T14:15:00+00:00",
                    "utc_end": "2026-12-01T14:16:00+00:00",
                    "revision": 500,
                    "task": {
                        "taskId": "c1-t1",
                        "role": "XO",
                        "mode": "DRAFT_ORDERS",
                        "state": "SUCCEEDED",
                        "answer": "Chunk 1 cycle 1 (global cycle 4).",
                        "fullOrders": [
                            {
                                "orderId": "o-c1-1",
                                "title": "Maneuver",
                                "body": "Adjust course south.",
                                "actionKind": "MOVE_UNIT",
                                "targetUnitId": "own-8",
                                "hasDestination": True,
                            }
                        ],
                        "children": [],
                    },
                },
                {
                    "type": "command",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc": "2026-12-01T14:16:03+00:00",
                    "command": ["order", "own-8", "--waypoint", "12.5,43.6"],
                    "ok": True,
                    "rc": 0,
                    "receipt": {"action": "set_waypoint", "status": "requested"},
                },
                {
                    "type": "cycle_summary",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc": "2026-12-01T14:16:05+00:00",
                    "own_units": 2,
                    "contacts": 7,
                    "hostile_contacts": 2,
                    "torpedo_alerts": 1,
                    "consult_task_ids": ["c1-t1"],
                    "actions": {"orders_issued": 1, "orders_ok": 1, "evasion_maneuvers": 1, "engagements": 0},
                },
                {
                    "type": "cycle_summary",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 2,
                    "utc": "2026-12-01T14:20:00+00:00",
                    "own_units": 2,
                    "contacts": 6,
                    "hostile_contacts": 1,
                    "torpedo_alerts": 0,
                    "consult_task_ids": [],
                    "actions": {"orders_issued": 0, "orders_ok": 0, "evasion_maneuvers": 0, "engagements": 0},
                },
                # Chunk 2: resets cycle back to 1..2 -> monotonic cycles 6..7 (after chunk 1 ended at 2!)
                {
                    "type": "consultation",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc_start": "2026-12-01T14:30:00+00:00",
                    "utc_end": "2026-12-01T14:31:00+00:00",
                    "revision": 900,
                    "task": {
                        "taskId": "c2-t1",
                        "role": "XO",
                        "mode": "DRAFT_ORDERS",
                        "state": "SUCCEEDED",
                        "answer": "Chunk 2 cycle 1 (global cycle 6).",
                        "fullOrders": [
                            {
                                "orderId": "o-c2-1",
                                "title": "Radar Sweep",
                                "body": "Vector AEW north.",
                                "actionKind": "MOVE_UNIT",
                                "targetUnitId": "own-116",
                                "hasDestination": True,
                            }
                        ],
                        "children": [],
                    },
                },
                {
                    "type": "command",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc": "2026-12-01T14:31:02+00:00",
                    "command": ["order", "own-116", "--altitude", "25000"],
                    "ok": True,
                    "rc": 0,
                    "receipt": {"action": "set_altitude", "status": "requested"},
                },
                {
                    "type": "cycle_summary",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 1,
                    "utc": "2026-12-01T14:31:04+00:00",
                    "own_units": 1,
                    "contacts": 5,
                    "hostile_contacts": 1,
                    "torpedo_alerts": 0,
                    "consult_task_ids": ["c2-t1"],
                    "actions": {"orders_issued": 1, "orders_ok": 1, "evasion_maneuvers": 0, "engagements": 0},
                },
                {
                    "type": "cycle_summary",
                    "game": "sea_power",
                    "session_id": sid,
                    "cycle": 2,
                    "utc": "2026-12-01T14:34:00+00:00",
                    "own_units": 1,
                    "contacts": 4,
                    "hostile_contacts": 0,
                    "torpedo_alerts": 0,
                    "consult_task_ids": [],
                    "actions": {"orders_issued": 0, "orders_ok": 0, "evasion_maneuvers": 0, "engagements": 0},
                },
            ]
            _write_jsonl(sp_dir / "decision-log.jsonl", rows)

            out_dir = root / "corpus"
            manifest = cpd.collect_and_write([sp_dir], out_dir=out_dir)

            # 3 + 2 + 2 = 7 distinct cycles across 3 chunks (NOT collapsed to 3!)
            self.assertEqual(manifest["runs"][0]["turns_or_cycles"], 7)
            self.assertEqual(manifest["runs"][0]["chunks_detected"], 3)
            self.assertEqual(manifest["totals"]["turns_or_cycles"], 7)

            trajs = {t["task_id"]: t for t in _read_jsonl(out_dir / "trajectories.jsonl")}
            self.assertEqual(trajs["c0-t1"]["turn_or_cycle"], 1)
            self.assertEqual(trajs["c0-t1"]["chunk_index"], 0)
            self.assertEqual(trajs["c1-t1"]["turn_or_cycle"], 4)
            self.assertEqual(trajs["c1-t1"]["chunk_index"], 1)
            self.assertEqual(trajs["c2-t1"]["turn_or_cycle"], 6)
            self.assertEqual(trajs["c2-t1"]["chunk_index"], 2)

            # Strictly isolated command linkage per chunk & time window (zero cross-chunk collision!)
            self.assertEqual(
                trajs["c0-t1"]["execution"]["applied_by_action"],
                {"engage_contact": 1, "set_emcon": 1},
            )
            self.assertEqual(trajs["c0-t1"]["execution"]["commands_total"], 2)
            self.assertEqual(
                trajs["c1-t1"]["execution"]["applied_by_action"],
                {"set_waypoint": 1},
            )
            self.assertEqual(trajs["c1-t1"]["execution"]["commands_total"], 1)
            self.assertEqual(
                trajs["c2-t1"]["execution"]["applied_by_action"],
                {"set_altitude": 1},
            )
            self.assertEqual(trajs["c2-t1"]["execution"]["commands_total"], 1)
            # Chronological deltas across chunks work properly (own_units: 2 -> 2 -> 1)
            self.assertEqual(trajs["c2-t1"]["situation"]["deltas"]["own_units_delta"], -1)

    def test_build_train_splits_deterministic_zero_leakage_and_quality_filtering(self) -> None:
        heldout_sid = next(iter(sorted(cpd.FORBIDDEN_HELDOUT_SESSIONS)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "playthrough-splits-test"
            run_dir.mkdir()

            # Write secret files that must never leak
            (run_dir / ".ingest-token").write_text("SECRET_INGEST_SPLIT_9999999", encoding="utf-8")
            (run_dir / ".control-token").write_text("SECRET_CONTROL_SPLIT_8888888", encoding="utf-8")

            # Build 3 HoS sessions + 2 Sea Power sessions + 1 heldout session,
            # plus failed consultation, civilian violation, concrete-order gold/silver, and directive negatives.
            def _make_consult_row(
                game: str,
                sid: str,
                tid: str,
                step: int,
                action_kind: str,
                *,
                state: str = "SUCCEEDED",
                answer: str = "Execute grounded tactical order.",
                target_obs: str = "contact-hostile-1",
                mode: str = "DRAFT_ORDERS",
            ) -> dict:
                step_key = "turn" if game == "hex_of_steel" else "cycle"
                return {
                    "type": "consultation",
                    "game": game,
                    step_key: step,
                    "session_id": sid,
                    "revision": step * 10,
                    "own_units": 10,
                    "contacts": 5,
                    "task": {
                        "taskId": tid,
                        "role": "XO",
                        "mode": mode,
                        "state": state,
                        "revision": step * 10,
                        "answer": answer,
                        "error": "HTTP 500" if state != "SUCCEEDED" else "",
                        "fullOrders": [
                            {
                                "orderId": f"ord-{tid}",
                                "title": f"Order {action_kind}",
                                "body": f"Execute {action_kind} on step {step}.",
                                "actionKind": action_kind,
                                "targetUnitId": "-100" if game == "hex_of_steel" else "own-8",
                                "targetObservationId": target_obs if action_kind == "ATTACK_TARGET" else "",
                                "hasDestination": action_kind == "MOVE_UNIT",
                            }
                        ],
                        "children": [],
                    },
                }

            log_rows: list[dict] = []
            # HoS session A (4 concrete turns + 1 directive negative + 1 FAILED consultation + 1 civilian violation)
            for idx, ak in enumerate(["ATTACK_TARGET", "MOVE_UNIT", "EMBARK_UNIT", "RESUPPLY_UNIT"], start=1):
                log_rows.append(_make_consult_row("hex_of_steel", "hos-sess-a", f"ha-{idx}", idx, ak))
                log_rows.append(
                    {
                        "type": "command",
                        "turn": idx,
                        "session_id": "hos-sess-a",
                        "args": ["attack_target", "-100", "5", "5"],
                        "rc": 0,
                        "receipt": {"Status": "completed", "Result": {"Outcome": "requested", "SessionId": "hos-sess-a"}},
                    }
                )
            log_rows.append(_make_consult_row("hex_of_steel", "hos-sess-a", "ha-dir", 5, "DIRECTIVE"))
            log_rows.append(
                {
                    "type": "command",
                    "turn": 5,
                    "session_id": "hos-sess-a",
                    "args": ["move_own_unit", "-100", "5", "5"],
                    "rc": 1,
                    "receipt": {"Status": "completed", "Result": {"Outcome": "rejected", "SessionId": "hos-sess-a"}},
                }
            )
            log_rows.append(
                _make_consult_row("hex_of_steel", "hos-sess-a", "ha-fail", 6, "ATTACK_TARGET", state="FAILED")
            )
            log_rows.append(
                _make_consult_row(
                    "hex_of_steel",
                    "hos-sess-a",
                    "ha-civ",
                    7,
                    "ATTACK_TARGET",
                    answer="Attacked civilian convoy at (4,4) with Authorization: Bearer RAWTOKENSHOULDSCRUB12345.",
                )
            )

            # HoS session B & C
            for sid, prefix in (("hos-sess-b", "hb"), ("hos-sess-c", "hc")):
                for idx, ak in enumerate(["ATTACK_TARGET", "MOVE_UNIT"], start=1):
                    log_rows.append(_make_consult_row("hex_of_steel", sid, f"{prefix}-{idx}", idx, ak))
                    log_rows.append(
                        {
                            "type": "command",
                            "turn": idx,
                            "session_id": sid,
                            "args": ["attack_target", "-100", "6", "6"],
                            "rc": 0,
                            "receipt": {"Status": "completed", "Result": {"Outcome": "applied", "SessionId": sid}},
                        }
                    )
                log_rows.append(_make_consult_row("hex_of_steel", sid, f"{prefix}-dir", 3, "DIRECTIVE"))
                log_rows.append(
                    {
                        "type": "command",
                        "turn": 3,
                        "session_id": sid,
                        "args": ["move_own_unit", "-100", "6", "6"],
                        "rc": 1,
                        "receipt": {"Status": "completed", "Result": {"Outcome": "rejected", "SessionId": sid}},
                    }
                )

            # Sea Power sessions A & B
            for sid, prefix in (("seapower-sess-a", "sa"), ("seapower-sess-b", "sb")):
                for idx, ak in enumerate(["ATTACK_TARGET", "MOVE_UNIT"], start=1):
                    log_rows.append(_make_consult_row("sea_power", sid, f"{prefix}-{idx}", idx, ak))
                    log_rows.append(
                        {
                            "type": "order",
                            "cycle": idx,
                            "session_id": sid,
                            "command": ["order", "own-8", "--engage", "contact-hostile-1"],
                            "receipt": {"action": "engage_contact", "status": "requested"},
                        }
                    )
                log_rows.append(_make_consult_row("sea_power", sid, f"{prefix}-dir", 3, "DIRECTIVE"))
                log_rows.append(
                    {
                        "type": "order",
                        "cycle": 3,
                        "session_id": sid,
                        "command": ["order", "own-8", "--engage", "contact-hostile-1"],
                        "receipt": {"action": "engage_contact", "status": "rejected"},
                    }
                )

            # Heldout session mixed in (must be completely excluded)
            log_rows.append(_make_consult_row("sea_power", heldout_sid, "heldout-1", 1, "ATTACK_TARGET"))
            _write_jsonl(run_dir / "decision-log.jsonl", log_rows)

            out1 = root / "corpus-1"
            out2 = root / "corpus-2"
            m1 = cpd.collect_and_write([run_dir], out_dir=out1, build_train_splits=True, val_ratio=0.25, split_seed=3407)
            m2 = cpd.collect_and_write([run_dir], out_dir=out2, build_train_splits=True, val_ratio=0.25, split_seed=3407)

            # Determinism check across independent runs
            for fname in ("sft_train.jsonl", "sft_val.jsonl", "dpo_train.jsonl", "dpo_val.jsonl"):
                self.assertEqual((out1 / fname).read_text(encoding="utf-8"), (out2 / fname).read_text(encoding="utf-8"))

            sm = json.loads((out1 / "split_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(sm["split_strategy"], "session_grouped")
            self.assertEqual(sm["hygiene"]["heldout_leaks"], 0)
            self.assertEqual(sm["hygiene"]["secret_pattern_matches"], 0)
            self.assertEqual(sm["hygiene"]["train_val_session_overlap"], 0)
            self.assertEqual(sm["hygiene"]["train_val_prompt_overlap"], 0)

            sft_train = _read_jsonl(out1 / "sft_train.jsonl")
            sft_val = _read_jsonl(out1 / "sft_val.jsonl")
            dpo_train = _read_jsonl(out1 / "dpo_train.jsonl")
            dpo_val = _read_jsonl(out1 / "dpo_val.jsonl")

            self.assertGreater(len(sft_train), 0)
            self.assertGreater(len(sft_val), 0)
            self.assertGreater(len(dpo_train), 0)
            self.assertGreater(len(dpo_val), 0)

            # Verify zero session overlap across SFT + DPO
            train_sids = (
                {r["metadata"]["session_id"] for r in sft_train}
                | {r["metadata"]["chosen_provenance"]["session_id"] for r in dpo_train}
                | {r["metadata"]["rejected_provenance"]["session_id"] for r in dpo_train}
            )
            val_sids = (
                {r["metadata"]["session_id"] for r in sft_val}
                | {r["metadata"]["chosen_provenance"]["session_id"] for r in dpo_val}
                | {r["metadata"]["rejected_provenance"]["session_id"] for r in dpo_val}
            )
            self.assertEqual(train_sids & val_sids, set())

            # Verify failed consultation & civilian violation NEVER enter SFT splits or DPO chosen
            all_sft_tids = {r["metadata"]["task_id"] for r in sft_train + sft_val}
            self.assertNotIn("ha-fail", all_sft_tids)
            self.assertNotIn("ha-civ", all_sft_tids)
            for row in sft_train + sft_val:
                self.assertEqual(row["metadata"]["state"], "SUCCEEDED")
                self.assertIn(row["quality_tier"], ("gold", "silver"))
                self.assertIn(row["reasoning_effort"], ("low", "none"))
                self.assertEqual([m["role"] for m in row["messages"]], ["system", "user", "assistant"])
                if row["has_concrete_orders"]:
                    self.assertEqual(row["split_priority"], "preferred_concrete")
                    for ak in row["concrete_order_actions"]:
                        self.assertIn(ak, cpd.PREFERRED_CONCRETE_ORDER_ACTIONS)

            for pair in dpo_train + dpo_val:
                self.assertNotIn(pair["metadata"]["chosen_provenance"]["task_id"], ("ha-fail", "ha-civ"))
                self.assertTrue(pair["prompt_messages"])
                self.assertTrue(pair["chosen"]["content"].strip())
                self.assertTrue(pair["rejected"]["content"].strip())

            # Verify ZERO heldout IDs and ZERO secret strings in ALL split files
            for fname in ("sft_train.jsonl", "sft_val.jsonl", "dpo_train.jsonl", "dpo_val.jsonl", "split_manifest.json"):
                blob = (out1 / fname).read_text(encoding="utf-8")
                for forbidden in cpd.FORBIDDEN_HELDOUT_SESSIONS:
                    self.assertNotIn(forbidden, blob)
                for secret in ("SECRET_INGEST_SPLIT_9999999", "SECRET_CONTROL_SPLIT_8888888", "RAWTOKENSHOULDSCRUB12345"):
                    self.assertNotIn(secret, blob)

            # Verify manifest includes train_splits summary and CLI parser accepts --build-train-splits
            self.assertIn("train_splits", m1)
            self.assertEqual(m1["train_splits"]["sft_train"], m2["train_splits"]["sft_train"])
            # Verify precautionary ROE phrasing does not falsely trigger friendly-fire rejection
            self.assertFalse(cpd.has_friendly_fire_violation_text("Requires immediate classification to avoid friendly fire."))
            self.assertTrue(cpd.has_friendly_fire_violation_text("Attacked civilian vessel near Perim Island."))
            parsed_cli = cpd.parse_args(["--scan-var", "--build-train-splits", "--val-ratio", "0.2", "--split-seed", "42"])
            self.assertTrue(parsed_cli.build_train_splits)
            self.assertAlmostEqual(parsed_cli.val_ratio, 0.2)
            self.assertEqual(parsed_cli.split_seed, 42)
            self.assertEqual(sm["hygiene"]["cross_turn_entity_mismatches"], 0)
            self.assertGreater(sm["hygiene"]["same_prompt_pairs"], 0)

    def test_different_turns_or_prompts_are_never_cross_paired_in_dpo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "playthrough-no-cross-turn"
            run_dir.mkdir()
            snap_t1 = _make_snapshot_pb(
                "no-cross-sess",
                "e1",
                "own-side",
                "hex-of-steel",
                10,
                1,
                [
                    {"id": "-111", "kind": "OWN_UNIT", "owner": "friendly", "label": "Matilda Turn1", "grid": (4, 4)},
                    {"id": "enemy-t1", "kind": "VISIBLE_CONTACT", "owner": "hostile", "label": "Breda Turn1", "grid": (5, 4)},
                ],
            )
            snap_t2 = _make_snapshot_pb(
                "no-cross-sess",
                "e1",
                "own-side",
                "hex-of-steel",
                20,
                2,
                [
                    {"id": "-222", "kind": "OWN_UNIT", "owner": "friendly", "label": "Spitfire Turn2", "grid": (8, 8)},
                    {"id": "enemy-t2", "kind": "VISIBLE_CONTACT", "owner": "hostile", "label": "CR42 Turn2", "grid": (9, 8)},
                ],
            )
            _create_evidence_db(
                run_dir / "evidence.sqlite",
                snapshots=[
                    ("no-cross-sess", "e1", "own-side", 10, snap_t1),
                    ("no-cross-sess", "e1", "own-side", 20, snap_t2),
                ],
                tasks=[
                    (
                        "turn1-gold",
                        "no-cross-sess",
                        "e1",
                        "own-side",
                        _make_task_pb(
                            "turn1-gold",
                            "no-cross-sess",
                            "e1",
                            "own-side",
                            revision=10,
                            drafted_orders=[("o1", "Strike Breda Turn1", 7)],
                        ),
                    ),
                    (
                        "turn2-bronze",
                        "no-cross-sess",
                        "e1",
                        "own-side",
                        _make_task_pb(
                            "turn2-bronze",
                            "no-cross-sess",
                            "e1",
                            "own-side",
                            revision=20,
                            drafted_orders=[("o2", "Hold Sector", 1)],
                        ),
                    ),
                ],
                orders=[
                    (
                        "o1",
                        "no-cross-sess",
                        _make_order_pb("o1", "turn1-gold", "Strike Breda Turn1", "Attack.", 7, "-111", "Matilda Turn1", "enemy-t1"),
                    ),
                    (
                        "o2",
                        "no-cross-sess",
                        _make_order_pb("o2", "turn2-bronze", "Hold Sector", "Hold.", 1, "-222", "Spitfire Turn2", "enemy-t2"),
                    ),
                ],
            )
            out_dir = root / "corpus"
            cpd.collect_and_write([run_dir], out_dir=out_dir)
            dpo = _read_jsonl(out_dir / "dpo_candidates.jsonl")
            self.assertTrue(dpo)
            for pair in dpo:
                self.assertNotEqual(pair["rejected"]["record_id"], "no-cross-sess:turn2-bronze")
                self.assertNotIn("-222", pair["rejected"]["content"])
                self.assertNotIn("enemy-t2", pair["rejected"]["content"])
                ok_pair, reasons = cpd.validate_same_prompt_dpo_pair(pair)
                self.assertTrue(ok_pair, reasons)

    def test_synthetic_same_prompt_negatives_for_draft_orders_and_briefing(self) -> None:
        draft_traj = {
            "record_id": "s1:t-draft",
            "session_id": "s1",
            "task_id": "t-draft",
            "turn_or_cycle": 1,
            "game": "hex_of_steel",
            "mode": "DRAFT_ORDERS",
            "quality_tier": "gold",
            "execution_reward": 0.9,
            "concrete_order_count": 1,
            "directive_order_count": 0,
            "thinking_effort": "low",
            "run_dir": "/tmp/run",
            "execution": {"apply_rate": 1.0, "commands_total": 1, "commands_applied": 1},
            "safety": {"error_flag": False, "friendly_fire_flag": False},
            "orders": [
                {
                    "title": "Assault Enemy Armor",
                    "body": "Attack hostile tank.",
                    "action_kind": "ATTACK_TARGET",
                    "target_unit_id": "-100",
                    "target_unit_label": "Matilda II",
                    "target_observation_id": "contact-hostile-1",
                }
            ],
        }
        brief_traj = {
            "record_id": "s1:t-brief",
            "session_id": "s1",
            "task_id": "t-brief",
            "turn_or_cycle": 1,
            "game": "sea_power",
            "mode": "BRIEFING",
            "quality_tier": "gold",
            "execution_reward": 0.85,
            "concrete_order_count": 0,
            "directive_order_count": 0,
            "thinking_effort": "off",
            "run_dir": "/tmp/run",
            "execution": {"apply_rate": 1.0, "commands_total": 0, "commands_applied": 0},
            "safety": {"error_flag": False, "friendly_fire_flag": False},
            "assessments": [
                {
                    "topic": "FORCE_POSTURE",
                    "urgency": "TIME_SENSITIVE",
                    "entityIds": ["own-8", "contact-7007"],
                    "text": "Hostile frigate within missile envelope.",
                    "uncertainty": "Speed unverified.",
                }
            ],
        }
        prompts_map = {
            "s1:t-draft": ([{"role": "system", "content": "sys"}, {"role": "user", "content": "own -100 target contact-hostile-1"}], "dataset_tool"),
            "s1:t-brief": ([{"role": "system", "content": "sys"}, {"role": "user", "content": "own-8 contact-7007"}], "dataset_tool"),
        }
        pairs = cpd.build_dpo_candidates([draft_traj, brief_traj], prompts_map, max_pairs_per_chosen=2)
        reasons = {p["reason"] for p in pairs}
        self.assertIn("synthetic:concrete_orders_vs_directive_only", reasons)
        self.assertIn("synthetic:duplicate_order", reasons)
        self.assertIn("synthetic:zero_entity_collapse", reasons)
        self.assertIn("synthetic:duplicate_topic", reasons)
        for pair in pairs:
            ok_pair, why = cpd.validate_same_prompt_dpo_pair(pair)
            self.assertTrue(ok_pair, why)

    def test_train_splits_rejects_foreign_entity_or_cross_turn_dpo_pair(self) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from train_splits import build_and_write_train_splits  # type: ignore

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "splits"
            trajs = [
                {
                    "record_id": "sess-1:task-1",
                    "session_id": "sess-1",
                    "task_id": "task-1",
                    "turn_or_cycle": 1,
                    "game": "hex_of_steel",
                    "mode": "DRAFT_ORDERS",
                    "role": "XO",
                    "state": "SUCCEEDED",
                    "quality_tier": "gold",
                    "execution_reward": 0.9,
                    "order_action_kind_counts": {"ATTACK_TARGET": 1},
                    "safety": {"error_flag": False, "friendly_fire_flag": False},
                }
            ]
            sft_cands = [
                {
                    "candidate_id": "sess-1:task-1",
                    "quality_tier": "gold",
                    "execution_reward": 0.9,
                    "reasoning_effort": "low",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "unit -100 attack contact-1"},
                        {"role": "assistant", "content": json.dumps({"draft_orders": [{"action_kind": "ATTACK_TARGET", "target_unit_id": "-100", "target_observation_id": "contact-1"}]})},
                    ],
                    "metadata": {"game": "hex_of_steel", "session_id": "sess-1", "task_id": "task-1", "mode": "DRAFT_ORDERS"},
                }
            ]
            prompts_map = {"sess-1:task-1": (sft_cands[0]["messages"][:2], "dataset_tool")}
            ph = cpd._prompt_hash(sft_cands[0]["messages"][:2])

            def _fake_dpo_builder(_trajs, _prompts, max_pairs_per_chosen=2):
                if not _trajs:
                    return []
                chosen_c = sft_cands[0]["messages"][2]["content"]
                bad_foreign = json.dumps({"draft_orders": [{"action_kind": "DIRECTIVE", "target_unit_id": "-999999", "target_observation_id": ""}]})
                good_syn = json.dumps({"draft_orders": [{"action_kind": "DIRECTIVE", "target_unit_id": "-100", "target_observation_id": ""}]})
                return [
                    {
                        "pair_id": "bad-foreign-1",
                        "reasoning_effort": "low",
                        "prompt": "unit -100",
                        "prompt_messages": sft_cands[0]["messages"][:2],
                        "chosen": {"content": chosen_c, "record_id": "sess-1:task-1"},
                        "rejected": {"content": bad_foreign, "record_id": "sess-1:foreign"},
                        "metadata": {
                            "game": "hex_of_steel",
                            "mode": "DRAFT_ORDERS",
                            "same_prompt": True,
                            "pair_source": "observed_same_prompt",
                            "chosen_prompt_hash": ph,
                            "rejected_prompt_hash": ph,
                            "chosen_provenance": {"session_id": "sess-1", "task_id": "task-1"},
                            "rejected_provenance": {"session_id": "sess-1", "task_id": "foreign"},
                        },
                    },
                    {
                        "pair_id": "good-syn-1",
                        "reasoning_effort": "low",
                        "prompt": "unit -100",
                        "prompt_messages": sft_cands[0]["messages"][:2],
                        "chosen": {"content": chosen_c, "record_id": "sess-1:task-1"},
                        "rejected": {"content": good_syn, "record_id": "sess-1:task-1#syn"},
                        "metadata": {
                            "game": "hex_of_steel",
                            "mode": "DRAFT_ORDERS",
                            "same_prompt": True,
                            "pair_source": "synthetic_same_prompt",
                            "chosen_prompt_hash": ph,
                            "rejected_prompt_hash": ph,
                            "chosen_provenance": {"session_id": "sess-1", "task_id": "task-1"},
                            "rejected_provenance": {"session_id": "sess-1", "task_id": "task-1"},
                        },
                    },
                ]

            sm = build_and_write_train_splits(
                trajs,
                sft_cands,
                prompts_map,
                out_dir,
                dpo_builder=_fake_dpo_builder,
                forbidden_heldout_sessions=cpd.FORBIDDEN_HELDOUT_SESSIONS,
                preferred_concrete_actions=cpd.PREFERRED_CONCRETE_ORDER_ACTIONS,
                assert_zero_leakage=cpd.assert_zero_leakage,
                assert_zero_secrets=cpd.assert_zero_secrets,
                detect_friendly_fire_text=cpd.has_friendly_fire_violation_text,
                validate_same_prompt_dpo_pair=cpd.validate_same_prompt_dpo_pair,
            )
            self.assertEqual(sm["hygiene"]["cross_turn_entity_mismatches"], 0)
            self.assertEqual(sm["hygiene"]["excluded_counts"].get("dpo_cross_turn_mismatch"), 1)
            dpo_train = _read_jsonl(out_dir / "dpo_train.jsonl")
            self.assertEqual([r["pair_id"] for r in dpo_train], ["good-syn-1"])

    def test_include_child_tasks_harvests_gold_only_with_prompt_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "playthrough-child"
            run_dir.mkdir()
            snap_pb = _make_snapshot_pb(
                "child-sess",
                "e1",
                "own-side",
                "hex-of-steel",
                5,
                1,
                [
                    {"id": "-100", "kind": "OWN_UNIT", "owner": "friendly", "label": "Panzer IV", "grid": (4, 4)},
                    {"id": "c-1", "kind": "VISIBLE_CONTACT", "owner": "hostile", "label": "T-34", "grid": (5, 4)},
                ],
            )
            _create_evidence_db(
                run_dir / "evidence.sqlite",
                snapshots=[("child-sess", "e1", "own-side", 5, snap_pb)],
                tasks=[
                    (
                        "xo-1",
                        "child-sess",
                        "e1",
                        "own-side",
                        _make_task_pb(
                            "xo-1",
                            "child-sess",
                            "e1",
                            "own-side",
                            role=12,
                            revision=5,
                            child_task_ids=["g3-gold", "g2-silver"],
                            drafted_orders=[("ord-xo", "Attack T-34", 7)],
                        ),
                    ),
                    (
                        "g3-gold",
                        "child-sess",
                        "e1",
                        "own-side",
                        _make_task_pb(
                            "g3-gold",
                            "child-sess",
                            "e1",
                            "own-side",
                            role=8,
                            revision=5,
                            parent_task_id="xo-1",
                            drafted_orders=[("ord-g3", "Engage T-34", 7)],
                        ),
                    ),
                    (
                        "g2-silver",
                        "child-sess",
                        "e1",
                        "own-side",
                        _make_task_pb(
                            "g2-silver",
                            "child-sess",
                            "e1",
                            "own-side",
                            role=7,
                            revision=5,
                            parent_task_id="xo-1",
                            drafted_orders=[("ord-g2", "Recon sector", 1)],
                        ),
                    ),
                ],
                orders=[
                    ("ord-xo", "child-sess", _make_order_pb("ord-xo", "xo-1", "Attack T-34", "Fire.", 7, "-100", "Panzer IV", "c-1")),
                    ("ord-g3", "child-sess", _make_order_pb("ord-g3", "g3-gold", "Engage T-34", "Concentrate fire.", 7, "-100", "Panzer IV", "c-1")),
                    ("ord-g2", "child-sess", _make_order_pb("ord-g2", "g2-silver", "Recon sector", "Monitor contacts.", 1, "", "", "")),
                ],
            )
            mock_tool = root / "mock-dataset-tool"
            mock_tool.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "if sys.argv[1] == 'export-prompt':\n"
                "    for line in sys.stdin:\n"
                "        if not line.strip(): continue\n"
                "        req = json.loads(line)\n"
                "        print(json.dumps({'system_with_addon': 'SYS:' + req['role'], 'user': 'USR:' + req['role']}))\n",
                encoding="utf-8",
            )
            os.chmod(mock_tool, os.stat(mock_tool).st_mode | stat.S_IEXEC)

            out_dir = root / "corpus"
            manifest = cpd.collect_and_write(
                [run_dir],
                out_dir=out_dir,
                export_prompts=True,
                dataset_tool=mock_tool,
                include_child_tasks=True,
            )
            self.assertEqual(manifest["totals"]["unique_consultations"], 1)
            self.assertEqual(manifest["totals"]["child_sft_candidates"], 1)
            sft = _read_jsonl(out_dir / "sft_candidates.jsonl")
            self.assertEqual(len(sft), 2)
            child_rows = [r for r in sft if r["metadata"].get("is_child_task")]
            self.assertEqual(len(child_rows), 1)
            self.assertEqual(child_rows[0]["kind"], "child_g3_order")
            self.assertEqual(child_rows[0]["messages"][0]["content"], "SYS:g3")

    def test_trim_concise_json_validates_and_relabel_option_a2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "playthrough-trim"
            run_dir.mkdir()
            snap_pb = _make_snapshot_pb(
                "trim-sess",
                "e1",
                "own-side",
                "hex-of-steel",
                3,
                1,
                [{"id": "-100", "kind": "OWN_UNIT", "owner": "friendly", "label": "Panzer IV", "grid": (2, 2)}],
            )
            long_body = (
                "First concise tactical movement sentence for unit -100. "
                + ("Extra verbose explanation sentence that repeats unit capabilities and weather disclaimers. " * 4)
            )
            _create_evidence_db(
                run_dir / "evidence.sqlite",
                snapshots=[("trim-sess", "e1", "own-side", 3, snap_pb)],
                tasks=[
                    (
                        "xo-trim",
                        "trim-sess",
                        "e1",
                        "own-side",
                        _make_task_pb(
                            "xo-trim",
                            "trim-sess",
                            "e1",
                            "own-side",
                            revision=3,
                            drafted_orders=[("ord-1", "Advance Panzer IV toward sector objective quickly and carefully", 3)],
                        ),
                    )
                ],
                orders=[
                    ("ord-1", "trim-sess", _make_order_pb("ord-1", "xo-trim", "Advance Panzer IV toward sector objective quickly and carefully", long_body, 3, "-100", "Panzer IV")),
                ],
            )
            mock_tool = root / "mock-dataset-tool"
            mock_tool.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "cmd = sys.argv[1]\n"
                "for line in sys.stdin:\n"
                "    if not line.strip(): continue\n"
                "    req = json.loads(line)\n"
                "    if cmd == 'export-prompt':\n"
                "        print(json.dumps({'system_with_addon': 'SYS', 'user': 'USR', 'evidence': {'evidence_id': 'ev-trim-ses-3'}, 'task_meta': {'mode': 2, 'evidence_id': 'ev-trim-ses-3'}}))\n"
                "    elif cmd == 'validate-completion':\n"
                "        c = json.loads(req['response']['message']['content'])\n"
                "        ok = 'evidence_ids' in c and 'draft_orders' in c and len(c['draft_orders'][0]['body']) <= 160\n"
                "        print(json.dumps({'valid': ok}))\n",
                encoding="utf-8",
            )
            os.chmod(mock_tool, os.stat(mock_tool).st_mode | stat.S_IEXEC)

            out_dir = root / "corpus"
            manifest = cpd.collect_and_write(
                [run_dir],
                out_dir=out_dir,
                export_prompts=True,
                dataset_tool=mock_tool,
                trim_concise_json=True,
                relabel_zero_thinking=True,
            )
            self.assertEqual(manifest["trim_concise_stats"]["trimmed_validated"], 1)
            sft = _read_jsonl(out_dir / "sft_candidates.jsonl")
            self.assertEqual(len(sft), 1)
            self.assertEqual(sft[0]["reasoning_effort"], "none")
            comp = json.loads(sft[0]["messages"][-1]["content"])
            self.assertIn("evidence_ids", comp)
            self.assertLessEqual(len(comp["draft_orders"][0]["body"]), 150)
            self.assertTrue(sft[0]["metadata"]["validate_completion_passed"])

    def test_fow_causal_destruction_dpo_pairs_generated_for_both_modes(self) -> None:
        draft_traj = {
            "record_id": "s1:t-draft",
            "session_id": "s1",
            "task_id": "t-draft",
            "turn_or_cycle": 1,
            "game": "hex_of_steel",
            "mode": "DRAFT_ORDERS",
            "quality_tier": "gold",
            "execution_reward": 0.9,
            "concrete_order_count": 1,
            "directive_order_count": 0,
            "thinking_effort": "low",
            "run_dir": "/tmp/run",
            "execution": {"apply_rate": 1.0, "commands_total": 1, "commands_applied": 1},
            "safety": {"error_flag": False, "friendly_fire_flag": False},
            "orders": [
                {
                    "title": "Assault Enemy Armor",
                    "body": "Attack hostile tank.",
                    "action_kind": "ATTACK_TARGET",
                    "target_unit_id": "-100",
                    "target_unit_label": "Matilda II",
                    "target_observation_id": "contact-hostile-1",
                }
            ],
        }
        brief_traj = {
            "record_id": "s1:t-brief",
            "session_id": "s1",
            "task_id": "t-brief",
            "turn_or_cycle": 1,
            "game": "sea_power",
            "mode": "BRIEFING",
            "quality_tier": "gold",
            "execution_reward": 0.85,
            "concrete_order_count": 0,
            "directive_order_count": 0,
            "thinking_effort": "low",
            "run_dir": "/tmp/run",
            "execution": {"apply_rate": 1.0, "commands_total": 0, "commands_applied": 0},
            "safety": {"error_flag": False, "friendly_fire_flag": False},
            "assessments": [
                {
                    "topic": "COVERAGE_LIMIT",
                    "urgency": "INFORMATIONAL",
                    "entityIds": ["own-116"],
                    "text": "own-116 absent from incomplete capture; disappearance unconfirmed.",
                    "uncertainty": "Sensor coverage incomplete.",
                }
            ],
        }
        prompts_map = {
            "s1:t-draft": ([{"role": "system", "content": "sys"}, {"role": "user", "content": "own -100 target contact-hostile-1"}], "dataset_tool"),
            "s1:t-brief": ([{"role": "system", "content": "sys"}, {"role": "user", "content": "own-116 incomplete capture"}], "dataset_tool"),
        }
        pairs = cpd.build_dpo_candidates([draft_traj, brief_traj], prompts_map, max_pairs_per_chosen=3)
        causal_modes = {p["metadata"]["mode"] for p in pairs if p["reason"] == "synthetic:causal_destruction_claim"}
        self.assertEqual(causal_modes, {"DRAFT_ORDERS", "BRIEFING"})
        for pair in pairs:
            ok_pair, why = cpd.validate_same_prompt_dpo_pair(pair)
            self.assertTrue(ok_pair, why)
            relabeled = cpd.relabel_zero_thinking_effort(pair)
            self.assertEqual(relabeled["reasoning_effort"], "none")

    def test_multiturn_tool_trajectory_hashing_and_train_qlora_render(self) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
        from train_splits import _prompt_hash, extract_prompt_messages  # type: ignore
        import train_qlora  # type: ignore

        tools = [{"type": "function", "function": {"name": "get_entity_history", "parameters": {"type": "object"}}}]
        msgs_a = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "check own-116"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "get_entity_history"}}]},
            {"role": "tool", "content": "{\"present\": false, \"complete\": false}"},
            {"role": "assistant", "content": "{\"assessments\": []}"},
        ]
        msgs_b = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "check own-116"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "get_entity_history"}}]},
            {"role": "tool", "content": "{\"present\": false, \"complete\": true, \"event\": \"destroyed\"}"},
            {"role": "assistant", "content": "{\"assessments\": []}"},
        ]
        pref_a = extract_prompt_messages(msgs_a)
        pref_b = extract_prompt_messages(msgs_b)
        self.assertEqual(len(pref_a), 4)
        self.assertNotEqual(_prompt_hash(pref_a, tools=tools), _prompt_hash(pref_b, tools=tools))
        self.assertNotEqual(_prompt_hash(pref_a, tools=tools), _prompt_hash(pref_a, tools=None))

        calls = []

        class _MockTok:
            def apply_chat_template(self, messages, **kwargs):
                calls.append((messages, kwargs))
                return "RENDERED"

        tok = _MockTok()
        train_qlora.render_inkling_chat(tok, msgs_a, reasoning_effort="none", tools=tools)
        train_qlora.render_inkling_chat(tok, msgs_a[:2], reasoning_effort="low", tools=None)
        self.assertEqual(calls[0][1]["tools"], tools)
        self.assertEqual(calls[0][1]["reasoning_effort"], "none")
        self.assertNotIn("tools", calls[1][1])
        self.assertEqual(calls[1][1]["reasoning_effort"], "low")


if __name__ == "__main__":
    unittest.main()
