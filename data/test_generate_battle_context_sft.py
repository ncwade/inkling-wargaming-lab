"""Unit tests for synthetic Battle Context generator, multi-turn tool masking, and v4 tools blend."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from data.build_tools_training_sets import build_training_sets
from data.build_v4_tools_blend import merge_and_verify_blend
from data.generate_battle_context_sft import (
    ENTITY_TOKEN_RE,
    generate_all_rows,
    harvest_live_tool_selection_rows,
    load_eval_exclusion_sets,
    production_tool_schemas,
    validate_and_split,
    write_jsonl,
)
from train.train_qlora import build_dpo_assistant_message, mask_inkling_assistant_labels


class BattleContextDatasetAndMaskingTests(unittest.TestCase):
    def test_all_six_families_and_zero_eval_contamination(self) -> None:
        sft_rows, dpo_rows, _ = generate_all_rows(
            seed=3418,
            counts={"f1": 6, "f2": 6, "f3": 6, "f4": 6, "f5": 4, "f6": 6},
            live_tool_db=None,
        )
        self.assertEqual(len(sft_rows), 34)
        self.assertEqual(len(dpo_rows), 34)
        sft_train, sft_val, dpo_train, dpo_val, manifest = validate_and_split(sft_rows, dpo_rows, seed=3418)
        self.assertEqual(len(sft_train) + len(sft_val), 34)
        self.assertEqual(len(dpo_train) + len(dpo_val), 34)
        self.assertGreaterEqual(len(sft_val), 1)
        h = manifest["hygiene"]
        self.assertEqual(h["heldout_leaks"], 0)
        self.assertEqual(h["eval_entity_overlaps"], 0)
        self.assertEqual(h["eval_case_id_overlaps"], 0)
        self.assertEqual(h["secret_pattern_matches"], 0)
        self.assertEqual(h["train_val_session_overlap"], 0)
        self.assertEqual(h["train_val_prompt_overlap"], 0)
        self.assertTrue(h["all_tool_args_are_dicts"])
        self.assertEqual(h["low_rows_with_thinking_pct"], 100.0)
        self.assertEqual(h["none_rows_without_thinking_pct"], 100.0)

        # Double-check against actual eval suites independently
        eval_case_ids, eval_entities = load_eval_exclusion_sets()
        self.assertIn("tool_fow_own116_incomplete_disappearance", eval_case_ids)
        self.assertIn("own-116", eval_entities)
        for r in sft_rows + dpo_rows:
            self.assertNotIn(r["metadata"]["case_id"], eval_case_ids)
            found = set(ENTITY_TOKEN_RE.findall(json.dumps(r)))
            self.assertEqual(found & eval_entities, set())

    def test_production_tool_schemas_have_dict_enum_constraints(self) -> None:
        tools = production_tool_schemas()
        self.assertEqual(len(tools), 5)
        by_name = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
        ws_props = by_name["query_workspace_state"]["properties"]
        arr_branch = ws_props["order_statuses"]["anyOf"][0]
        self.assertEqual(arr_branch["items"]["enum"], ["DRAFT", "APPROVED", "REJECTED", "CANCELLED"])
        for params in by_name.values():
            self.assertFalse(params["additionalProperties"])

    def test_mask_inkling_assistant_labels_masks_tool_turns_to_minus_100(self) -> None:
        # Simulated token IDs:
        # 10=SYS_START, 11=sys_tok, 20=USR_START, 21=usr_tok, 30=MODEL_START, 31=tool_call_tok,
        # 39=MODEL_END, 40=TOOL_START, 41=tool_res_1, 42=tool_res_2, 50=END_MSG, 32=think_tok,
        # 33=json_tok, 99=PAD
        ids = [10, 11, 20, 21, 30, 31, 39, 40, 41, 42, 50, 30, 30, 32, 33, 39, 99]
        labels = mask_inkling_assistant_labels(ids, model_start_id=30, model_end_id=39, pad_id=99)
        expected = [
            -100, -100,       # system
            -100, -100,       # user
            -100, 31, 39,     # assistant turn 1 (tool call unmasked, opening 30 masked)
            -100, -100, -100, -100,  # <|message_tool|> result span masked!
            -100, 30, 32, 33, 39,    # assistant turn 2 (opening 30 masked, internal 30/think/json/end kept)
            -100,             # pad
        ]
        self.assertEqual(labels, expected)

    def test_dpo_assistant_message_builder_preserves_tool_calls_dict_args(self) -> None:
        comp = {
            "content": "",
            "reasoning_content": "Inspect omitted rows first.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "query_observations", "arguments": {"kind": "OWN_UNIT", "limit": 10}},
                }
            ],
        }
        msg = build_dpo_assistant_message(comp)
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(msg["reasoning_content"], "Inspect omitted rows first.")
        self.assertIsInstance(msg["tool_calls"][0]["function"]["arguments"], dict)

    def test_merge_and_verify_blend_round_trip(self) -> None:
        sft_rows, dpo_rows, _ = generate_all_rows(
            seed=77,
            counts={"f1": 2, "f2": 2, "f3": 2, "f4": 2, "f5": 2, "f6": 2},
            live_tool_db=None,
        )
        st, sv, dt, dv, _ = validate_and_split(sft_rows, dpo_rows, seed=77)
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            base_dir = tpath / "base"
            extra_dir = tpath / "extra"
            out_dir = tpath / "merged"
            # Minimal valid base rows
            base_sft_tr = [
                {
                    "reasoning_effort": "none",
                    "messages": [{"role": "user", "content": "base prompt"}, {"role": "assistant", "content": "{}"}],
                    "metadata": {"blend_source": "playthrough_v4", "session_id": "base-s1"},
                }
            ]
            base_sft_val = [
                {
                    "reasoning_effort": "low",
                    "messages": [
                        {"role": "user", "content": "base val prompt"},
                        {"role": "assistant", "reasoning_content": "ok", "content": "{}"},
                    ],
                    "metadata": {"blend_source": "pilot_ref", "session_id": "base-s2"},
                }
            ]
            base_dpo_tr = [
                {
                    "reasoning_effort": "none",
                    "reason": "synthetic:duplicate_topic",
                    "prompt_messages": [{"role": "user", "content": "dpo tr"}],
                    "chosen": {"content": "{\"ok\":true}"},
                    "rejected": {"content": "{\"ok\":false}"},
                    "metadata": {"chosen_provenance": {"session_id": "base-s1"}},
                }
            ]
            base_dpo_val = [
                {
                    "reasoning_effort": "none",
                    "reason": "synthetic:duplicate_topic",
                    "prompt_messages": [{"role": "user", "content": "dpo val"}],
                    "chosen": {"content": "{\"ok\":true}"},
                    "rejected": {"content": "{\"ok\":false}"},
                    "metadata": {"chosen_provenance": {"session_id": "base-s2"}},
                }
            ]
            write_jsonl(base_dir / "sft_train.jsonl", base_sft_tr)
            write_jsonl(base_dir / "sft_val.jsonl", base_sft_val)
            write_jsonl(base_dir / "dpo_train.jsonl", base_dpo_tr)
            write_jsonl(base_dir / "dpo_val.jsonl", base_dpo_val)

            write_jsonl(extra_dir / "sft_train.jsonl", st)
            write_jsonl(extra_dir / "sft_val.jsonl", sv)
            write_jsonl(extra_dir / "dpo_train.jsonl", dt)
            write_jsonl(extra_dir / "dpo_val.jsonl", dv)

            manifest = merge_and_verify_blend(base_dir=base_dir, extra_dirs=[extra_dir], out_dir=out_dir, seed=77)
            self.assertEqual(manifest["sft_train"]["count"], 1 + len(st))
            self.assertEqual(manifest["sft_val"]["count"], 1 + len(sv))
            self.assertEqual(manifest["hygiene"]["heldout_leaks"], 0)
            self.assertTrue(manifest["hygiene"]["all_tool_args_are_dicts"])

    def test_build_tools_training_sets_stratified_and_hygiene(self) -> None:
        sft_rows, dpo_rows, _ = generate_all_rows(
            seed=99,
            counts={"f1": 2, "f2": 2, "f3": 2, "f4": 2, "f5": 2, "f6": 2},
            live_tool_db=None,
        )
        st, sv, dt, dv, _ = validate_and_split(sft_rows, dpo_rows, seed=99)
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            base_dir = tpath / "base"
            extra_dir = tpath / "extra"
            warm_dir = tpath / "warm"
            full_dir = tpath / "full"

            base_sft_tr = [
                {
                    "reasoning_effort": "none" if i % 2 == 0 else "low",
                    "messages": (
                        [{"role": "user", "content": f"base tr {i}"}, {"role": "assistant", "content": "{}"}]
                        if i % 2 == 0
                        else [
                            {"role": "user", "content": f"base tr {i}"},
                            {"role": "assistant", "reasoning_content": "plan", "content": "{}"},
                        ]
                    ),
                    "metadata": {
                        "blend_source": "playthrough_v4" if i % 3 else "pilot_ref",
                        "session_id": f"tr-s-{i // 2}",
                    },
                }
                for i in range(12)
            ]
            base_sft_val = [
                {
                    "reasoning_effort": "none" if i % 2 == 0 else "low",
                    "messages": (
                        [{"role": "user", "content": f"base val {i}"}, {"role": "assistant", "content": "{}"}]
                        if i % 2 == 0
                        else [
                            {"role": "user", "content": f"base val {i}"},
                            {"role": "assistant", "reasoning_content": "plan", "content": "{}"},
                        ]
                    ),
                    "metadata": {"blend_source": "pilot_ref", "session_id": f"val-s-{i}"},
                }
                for i in range(6)
            ]
            # Deliberately skewed base DPO reasons (dominant vs rare) to verify balanced capping
            reasons_tr = ["synthetic:causal_destruction_claim"] * 10 + [
                "synthetic:duplicate_topic",
                "synthetic:stationary_fallacy",
                "stage2:verbose_tokens:520",
                "stage2:verbose_tokens:540",
            ]
            base_dpo_tr = [
                {
                    "reasoning_effort": "none" if i % 2 == 0 else "low",
                    "reason": rsn,
                    "prompt_messages": [{"role": "user", "content": f"dpo tr {i}"}],
                    "chosen": {"content": "{\"ok\":true}"},
                    "rejected": {"content": "{\"ok\":false}"},
                    "metadata": {"chosen_provenance": {"session_id": f"tr-s-{i % 6}"}},
                }
                for i, rsn in enumerate(reasons_tr)
            ]
            base_dpo_val = [
                {
                    "reasoning_effort": "none",
                    "reason": "synthetic:duplicate_topic" if i < 4 else "synthetic:causal_destruction_claim",
                    "prompt_messages": [{"role": "user", "content": f"dpo val {i}"}],
                    "chosen": {"content": "{\"ok\":true}"},
                    "rejected": {"content": "{\"ok\":false}"},
                    "metadata": {"chosen_provenance": {"session_id": f"val-s-{i}"}},
                }
                for i in range(6)
            ]

            write_jsonl(base_dir / "sft_train.jsonl", base_sft_tr)
            write_jsonl(base_dir / "sft_val.jsonl", base_sft_val)
            write_jsonl(base_dir / "dpo_train.jsonl", base_dpo_tr)
            write_jsonl(base_dir / "dpo_val.jsonl", base_dpo_val)

            write_jsonl(extra_dir / "sft_train.jsonl", st)
            write_jsonl(extra_dir / "sft_val.jsonl", sv)
            write_jsonl(extra_dir / "dpo_train.jsonl", dt)
            write_jsonl(extra_dir / "dpo_val.jsonl", dv)

            res = build_training_sets(
                base_dir=base_dir,
                extra_dir=extra_dir,
                warmstart_out=warm_dir,
                full_out=full_dir,
                warm_sft_replay_train=6,
                warm_sft_replay_val=3,
                warm_dpo_replay_train=6,
                warm_dpo_replay_val=3,
                full_dpo_replay_train=8,
                full_dpo_replay_val=4,
            )
            self.assertEqual(res["warmstart"]["sft_train"]["count"], len(st) + 6)
            self.assertEqual(res["warmstart"]["sft_val"]["count"], len(sv) + 3)
            self.assertEqual(res["warmstart"]["dpo_train"]["count"], len(dt) + 6)
            self.assertEqual(res["warmstart"]["dpo_val"]["count"], len(dv) + 3)
            self.assertEqual(res["warmstart"]["sft_train"]["with_tools"], len(st))

            self.assertEqual(res["full"]["sft_train"]["count"], len(base_sft_tr) + len(st))
            self.assertEqual(res["full"]["sft_val"]["count"], len(base_sft_val) + len(sv))
            self.assertEqual(res["full"]["dpo_train"]["count"], len(dt) + 8)
            self.assertEqual(res["full"]["dpo_val"]["count"], len(dv) + 4)
            # Dominant reason must be capped while rare replay reasons remain present
            self.assertLess(res["full"]["dpo_train"]["by_reason"]["synthetic:causal_destruction_claim"], 10)
            self.assertIn("synthetic:duplicate_topic", res["full"]["dpo_train"]["by_reason"])
            for key in ("warmstart", "full"):
                self.assertEqual(res[key]["hygiene"]["train_val_session_overlap"], 0)
                self.assertEqual(res[key]["hygiene"]["train_val_prompt_overlap"], 0)
                self.assertTrue(res[key]["hygiene"]["all_tool_args_are_dicts"])

    def test_skipped_required_tool_call_covers_none_and_low_effort(self) -> None:
        _, dpo_rows, _ = generate_all_rows(
            seed=3418,
            counts={"f1": 0, "f2": 0, "f3": 8, "f4": 0, "f5": 0, "f6": 0},
            live_tool_db=None,
        )
        skipped_efforts = {
            r["reasoning_effort"]
            for r in dpo_rows
            if r.get("reason") == "synthetic:skipped_required_tool_call"
        }
        self.assertEqual(skipped_efforts, {"none", "low"})

    def test_harvest_live_tool_selection_rows_exports_dataset_tool_system_user_and_consultations(self) -> None:
        import os
        import sqlite3
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            harness_repo = tpath / "harness"
            dt_path = harness_repo / "target" / "debug" / "dataset-tool"
            dt_path.parent.mkdir(parents=True, exist_ok=True)
            req_dump = tpath / "captured_reqs.jsonl"
            dt_path.write_text(
                f"#!/usr/bin/env python3\n"
                f"import json, sys\n"
                f"req = json.loads(sys.stdin.read())\n"
                f"with open({str(req_dump)!r}, 'a') as f:\n"
                f"    f.write(json.dumps(req) + '\\n')\n"
                f"assert sys.argv[1] == 'export-prompt'\n"
                f"assert 'db' in req and 'routing_config' in req and 'revision' in req\n"
                f"print(json.dumps({{'system_with_addon': 'SYS ' + req['role'], 'user': 'USR ' + req['mode']}}))\n",
                encoding="utf-8",
            )
            os.chmod(dt_path, 0o755)
            routing_cfg = tpath / "routing.json"
            routing_cfg.write_text("{}", encoding="utf-8")

            db_path = tpath / "evidence.sqlite"
            con = sqlite3.connect(str(db_path))
            con.execute("CREATE TABLE assistant_tasks (task_id TEXT PRIMARY KEY, payload BLOB)")
            con.execute(
                "CREATE TABLE assistant_tool_calls ("
                "cursor INTEGER PRIMARY KEY, task_id TEXT, round INTEGER, call_index INTEGER, "
                "tool_name TEXT, arguments_json TEXT, status TEXT)"
            )
            con.execute(
                "INSERT INTO assistant_tasks VALUES (?, ?)",
                ("xo-task-111122223333", b"dummy"),
            )
            con.execute(
                "INSERT INTO assistant_tool_calls VALUES (1, ?, 0, 0, ?, ?, 'ok')",
                ("xo-task-111122223333", "query_observations", '{"kind": "OWN_UNIT", "only_omitted_from_prompt": true}'),
            )
            con.commit()
            con.close()

            fake_tasks = {
                b"dummy": {
                    "taskId": "xo-task-111122223333",
                    "sessionId": "safe-session-001",
                    "epoch": "ep-1",
                    "observerId": "own-side",
                    "role": "XO",
                    "mode": "DRAFT_ORDERS",
                    "state": "SUCCEEDED",
                    "revision": 12,
                    "question": "Draft orders.",
                    "standingOrders": "Hold line.",
                    "model": "inkling-2-mini-wargaming",
                    "thinkingEffort": "low",
                    "childTaskIds": [],
                }
            }
            with mock.patch(
                "data.generate_battle_context_sft.decode_assistant_task_pb",
                side_effect=lambda raw: fake_tasks[raw],
            ):
                rows, stats = harvest_live_tool_selection_rows(db_path, harness_repo, routing_cfg)

            self.assertEqual(stats["candidates"], 1)
            self.assertEqual(stats["exported"], 1)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["messages"][0]["content"], "SYS xo")
            self.assertEqual(rows[0]["messages"][1]["content"], "USR draft_orders")
            self.assertEqual(rows[0]["reasoning_effort"], "low")
            captured = json.loads(req_dump.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(captured["revision"], 12)
            self.assertEqual(captured["role"], "xo")

    def test_multi_db_harvest_infers_game_and_balances_child_efforts(self) -> None:
        import os
        import sqlite3
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            harness_repo = tpath / "harness"
            dt_path = harness_repo / "target" / "debug" / "dataset-tool"
            dt_path.parent.mkdir(parents=True, exist_ok=True)
            dt_path.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps({'system_with_addon': 'SYS ' + req['role'], 'user': 'USR ' + req['session_id']}))\n",
                encoding="utf-8",
            )
            os.chmod(dt_path, 0o755)
            routing_cfg = tpath / "routing.json"
            routing_cfg.write_text("{}", encoding="utf-8")

            def make_db(name: str, entries: list[tuple[str, str, str]]) -> tuple[Path, dict[bytes, dict[str, object]]]:
                dbp = tpath / name
                con = sqlite3.connect(str(dbp))
                con.execute("CREATE TABLE assistant_tasks (task_id TEXT PRIMARY KEY, payload BLOB)")
                con.execute(
                    "CREATE TABLE assistant_tool_calls ("
                    "cursor INTEGER PRIMARY KEY, task_id TEXT, round INTEGER, call_index INTEGER, "
                    "tool_name TEXT, arguments_json TEXT, status TEXT)"
                )
                mapping: dict[bytes, dict[str, object]] = {}
                for i, (tid, sid, role) in enumerate(entries, 1):
                    tok = tid.encode("utf-8")
                    con.execute("INSERT INTO assistant_tasks VALUES (?, ?)", (tid, tok))
                    con.execute(
                        "INSERT INTO assistant_tool_calls VALUES (?, ?, 0, 0, ?, ?, 'ok')",
                        (i, tid, "query_observations", '{"kind": "OWN_UNIT", "only_omitted_from_prompt": true}'),
                    )
                    mapping[tok] = {
                        "taskId": tid,
                        "sessionId": sid,
                        "epoch": "ep-1",
                        "observerId": "own-side",
                        "role": role,
                        "mode": "DRAFT_ORDERS",
                        "state": "SUCCEEDED",
                        "revision": 5,
                        "question": "Draft orders.",
                        "standingOrders": "Advance.",
                        "model": "inkling-2-mini-wargaming",
                        "thinkingEffort": "low",
                        "childTaskIds": [],
                    }
                con.commit()
                con.close()
                return dbp, mapping

            db_sp, m_sp = make_db(
                "sp.sqlite",
                [
                    ("sp-g2-task-0001", "seapower-02-narvik-abc", "INTELLIGENCE"),
                    ("sp-g3-task-0002", "seapower-02-narvik-abc", "OPERATIONS_AND_TRAINING"),
                ],
            )
            db_hos, m_hos = make_db(
                "hos.sqlite",
                [
                    ("hos-g4-task-0003", "khalkhin-abc-123", "LOGISTICS"),
                    ("hos-xo-task-0004", "khalkhin-abc-123", "XO"),
                ],
            )
            merged_map = {**m_sp, **m_hos}

            with mock.patch(
                "data.generate_battle_context_sft.decode_assistant_task_pb",
                side_effect=lambda raw: merged_map[raw],
            ):
                sft_rows, _, extra = generate_all_rows(
                    seed=123,
                    counts={"f1": 0, "f2": 0, "f3": 0, "f4": 0, "f5": 0, "f6": 0},
                    live_tool_db=[db_sp, db_hos],
                    harness_repo=harness_repo,
                    routing_config=routing_cfg,
                )

            self.assertEqual(extra["live_stats"]["exported"], 4)
            self.assertEqual(extra["live_stats"]["by_game"], {"sea_power": 2, "hex_of_steel": 2})
            sp_efforts = sorted(r["reasoning_effort"] for r in sft_rows if r["metadata"]["game"] == "sea_power")
            self.assertEqual(sp_efforts, ["low", "none"])
            _, _, _, _, manifest = validate_and_split(sft_rows, [], seed=123)
            self.assertEqual(manifest["hygiene"]["low_rows_with_thinking_pct"], 100.0)
            self.assertEqual(manifest["hygiene"]["none_rows_without_thinking_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
