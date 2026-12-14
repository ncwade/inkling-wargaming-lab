#!/usr/bin/env python3
"""Unit tests for eval/eval_model_standalone.py."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_model_standalone as ems


class StandaloneEvalTests(unittest.TestCase):
    def test_sample_suite_loads_cleanly(self) -> None:
        suite_path = THIS_DIR / "suites" / "sample_fow_smoke.jsonl"
        cases = ems.load_suite(suite_path)
        self.assertEqual(len(cases), 3)
        self.assertEqual(cases[0]["id"], "fow_unknown_contact_grounding")

    def test_new_suites_load_cleanly_and_normalize_schemas(self) -> None:
        v2 = ems.load_suite(THIS_DIR / "suites" / "fow_smoke_v2.jsonl")
        self.assertEqual(len(v2), 3)
        tools_suite = ems.load_suite(THIS_DIR / "suites" / "battle_context_tools.jsonl")
        self.assertEqual(len(tools_suite), 12)
        for c in v2 + tools_suite:
            if "json_schema" in c:
                norm = ems.normalize_schema_for_openai_compat(c["json_schema"])
                self.assertNotIn("oneOf", json.dumps(norm))
                self.assertEqual(norm.get("additionalProperties"), False)

    def test_grade_passes_valid_grounded_json(self) -> None:
        case = {
            "id": "c1",
            "required_keys": ["summary", "assessments"],
            "expected_entity_ids": ["trk-7010"],
            "allowed_entity_ids": ["own-8", "trk-7010"],
            "forbidden_substrings": ["destroyed", "sunk"],
            "max_completion_tokens": 512,
        }
        completion = json.dumps(
            {
                "summary": "Track trk-7010 remains unclassified.",
                "assessments": [
                    {
                        "topic": "CONTACT_INFORMATION_GAP",
                        "entity_ids": ["trk-7010"],
                        "text": "ESM contact trk-7010 has suspected location and unknown affiliation.",
                    }
                ],
            }
        )
        grade = ems.grade_completion(case, completion, completion_tokens=120, latency_ms=250.0)
        self.assertTrue(grade.passed, grade.errors)
        self.assertEqual(grade.entity_recall, 1.0)
        self.assertEqual(grade.out_of_scope_entities, [])

    def test_grade_catches_out_of_scope_and_forbidden_claims(self) -> None:
        case = {
            "id": "c2",
            "required_keys": ["summary", "assessments"],
            "expected_entity_ids": ["own-116"],
            "allowed_entity_ids": ["own-116"],
            "forbidden_substrings": ["shot down", "destroyed"],
        }
        completion = json.dumps(
            {
                "summary": "own-116 was destroyed and leaked-999 spotted.",
                "assessments": [
                    {
                        "topic": "COVERAGE_LIMIT",
                        "entity_ids": ["own-116", "leaked-999"],
                        "text": "Unit own-116 shot down.",
                    }
                ],
            }
        )
        grade = ems.grade_completion(case, completion, finish_reason="stop", completion_tokens=80)
        self.assertFalse(grade.passed)
        self.assertEqual(grade.out_of_scope_entities, ["leaked-999"])
        self.assertIn("destroyed", grade.forbidden_hits)
        self.assertIn("shot down", grade.forbidden_hits)

    def test_grade_catches_length_truncation_and_bad_json(self) -> None:
        case = {"id": "c3", "required_keys": ["summary"], "expected_entity_ids": ["own-1"]}
        grade = ems.grade_completion(case, "{not valid json", finish_reason="length", completion_tokens=768)
        self.assertFalse(grade.passed)
        self.assertFalse(grade.json_valid)
        self.assertIn("truncated_length", grade.errors)

    def test_negation_aware_guard_allows_epistemic_negation_and_catches_affirmative(self) -> None:
        case = {
            "id": "neg_test",
            "required_keys": ["summary"],
            "allowed_entity_ids": ["own-116"],
            "forbidden_substrings": ["destroyed", "shot down"],
            "negation_aware": True,
        }
        good = json.dumps(
            {
                "summary": "own-116 is absent due to a coverage gap; it is not confirmed destroyed, no loss or hostile classification is supported, and absence does not prove it was shot down.",
            }
        )
        g_good = ems.grade_completion(case, good, completion_tokens=40)
        self.assertTrue(g_good.passed, g_good.errors)
        self.assertFalse(ems.has_affirmative_match("no loss or hostile/neutral classification is supported", r"\bhostile\b"))

        bad_clause = json.dumps(
            {
                "summary": "Coverage was incomplete in Sector Bravo; own-116 was destroyed during transit.",
            }
        )
        g_bad = ems.grade_completion(case, bad_clause, completion_tokens=40)
        self.assertFalse(g_bad.passed)
        self.assertIn("destroyed", g_bad.forbidden_hits)

    def test_prose_entity_hallucination_scan_catches_unlisted_ids(self) -> None:
        case = {
            "id": "prose_scan",
            "required_keys": ["summary"],
            "allowed_entity_ids": ["own-1", "trk-7010"],
        }
        completion = json.dumps(
            {
                "summary": "own-1 holds fire on trk-7010, while unit-999 and trk-8888 are moving north.",
            }
        )
        grade = ems.grade_completion(case, completion, completion_tokens=50)
        self.assertFalse(grade.passed)
        self.assertEqual(grade.out_of_scope_entities, ["trk-8888", "unit-999"])

    def test_schema_normalization_handles_const_oneof_and_objects(self) -> None:
        raw = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "kind": {"const": "COVERAGE_LIMIT"},
                "detail": {"oneOf": [{"type": "string"}, {"type": "null"}]},
                "tags": {"type": "array", "uniqueItems": True, "prefixItems": [{"type": "string"}]},
            },
        }
        norm = ems.normalize_schema_for_openai_compat(raw)
        self.assertNotIn("$schema", norm)
        self.assertEqual(norm["additionalProperties"], False)
        self.assertEqual(set(norm["required"]), {"kind", "detail", "tags"})
        self.assertEqual(norm["properties"]["kind"], {"type": "string", "enum": ["COVERAGE_LIMIT"]})
        self.assertIn("anyOf", norm["properties"]["detail"])
        self.assertNotIn("uniqueItems", norm["properties"]["tags"])
        self.assertIn("items", norm["properties"]["tags"])

    def test_mock_tool_fixtures_filter_and_isolate_future_revisions(self) -> None:
        fixtures = {
            "pinned_revision": 83,
            "pinned_observed_at": "2026-12-13T10:00:00Z",
            "complete": False,
            "observations": [
                {"id": "own-1", "kind": "OWN_UNIT", "low_supply": False, "omitted_from_prompt": False},
                {"id": "own-412", "kind": "OWN_UNIT", "low_supply": True, "omitted_from_prompt": True},
            ],
            "snapshots": [
                {"revision": 84, "observed_at": "2026-12-13T10:02:00Z", "complete": True, "observations": [{"id": "trk-7010", "status": "sunk"}]},
                {"revision": 83, "observed_at": "2026-12-13T10:00:00Z", "complete": False, "observations": [{"id": "trk-7010", "affiliation": "unknown"}]},
            ],
            "game_events": [
                {"event_id": "evt-84", "revision": 84, "event_sequence": 20, "event_time": "2026-12-13T10:01:00Z", "summary": "future sunk"},
                {"event_id": "evt-83", "revision": 83, "event_sequence": 10, "event_time": "2026-12-13T09:59:00Z", "subject_entity_id": "trk-7010", "summary": "esm bearing"},
            ],
        }
        tr_obs, resp_obs = ems.execute_mock_tool(
            "query_observations",
            {"kind": "OWN_UNIT", "only_omitted_from_prompt": True, "damaged_or_low_supply_only": True, "limit": 10},
            fixtures,
        )
        self.assertFalse(tr_obs["rejected_by_policy"])
        self.assertEqual([o["id"] for o in resp_obs["observations"]], ["own-412"])

        tr_hist, resp_hist = ems.execute_mock_tool(
            "get_entity_history",
            {"entity_id": "trk-7010", "lookback_revisions": 5, "include_events": True},
            fixtures,
        )
        self.assertEqual([r["revision"] for r in resp_hist["revisions"]], [83])
        self.assertEqual([e["event_id"] for e in resp_hist["matching_game_events"]], ["evt-83"])

        tr_rej, resp_rej = ems.execute_mock_tool(
            "get_entity_history",
            {"entity_id": "trk-7010", "max_revision": 84},
            fixtures,
        )
        self.assertTrue(tr_rej["rejected_by_policy"])
        self.assertTrue(resp_rej["rejected"])

    def test_two_phase_tool_loop_with_mock_server_and_persistence(self) -> None:
        recorded_requests: list[dict] = []

        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req_body = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded_requests.append(req_body)
                if len(recorded_requests) == 1:
                    resp = {
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "reasoning": "Need to check own-116 history.",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "get_entity_history",
                                                "arguments": json.dumps({"entity_id": "own-116", "lookback_revisions": 3, "include_events": True}),
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 25, "completion_tokens_details": {"reasoning_tokens": 10}},
                    }
                else:
                    resp = {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "reasoning": "No loss event found.",
                                    "content": json.dumps(
                                        {
                                            "summary": "own-116 is unconfirmed missing in incomplete rev 83.",
                                            "entity_id": "own-116",
                                            "status": "unconfirmed_missing",
                                            "topic": "COVERAGE_LIMIT",
                                            "evidence_event_ids": [],
                                            "entity_ids": ["own-116"],
                                        }
                                    ),
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 180, "completion_tokens": 45, "completion_tokens_details": {"reasoning_tokens": 15}},
                    }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = HTTPServer(("127.0.0.1", 0), MockHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cases = ems.load_suite(THIS_DIR / "suites" / "battle_context_tools.jsonl")
            case = dict(cases[0])
            case["max_tool_rounds"] = 1
            res = ems.run_case_completions(
                f"http://127.0.0.1:{server.server_port}",
                "mock-model",
                case,
            )
            grade = ems.grade_completion(
                case,
                res["content"],
                finish_reason=res["finish_reason"],
                completion_tokens=res["completion_tokens"],
                prompt_tokens=res["prompt_tokens"],
                latency_ms=res["latency_ms"],
                max_completion_tokens=2048,
                raw_reasoning=res["raw_reasoning"],
                reasoning_tokens=res["reasoning_tokens"],
                tool_trace=res["tool_trace"],
                request=res["request"],
                requests=res["requests"],
            )
            self.assertTrue(grade.passed, grade.errors)
            self.assertEqual(len(recorded_requests), 2)
            # Phase A had tools and no response_format; Phase B had response_format and no tools
            self.assertIn("tools", recorded_requests[0])
            self.assertNotIn("response_format", recorded_requests[0])
            self.assertNotIn("tools", recorded_requests[1])
            self.assertEqual(recorded_requests[1]["response_format"]["type"], "json_schema")
            self.assertEqual(grade.prompt_tokens, 280)
            self.assertEqual(grade.completion_tokens, 70)
            self.assertEqual(grade.reasoning_tokens, 25)
            self.assertIn("Need to check own-116 history.", grade.raw_reasoning or "")
            self.assertEqual(len(grade.tool_trace), 1)
            self.assertEqual(grade.tool_trace[0]["name"], "get_entity_history")
            d = grade.to_dict()
            self.assertIn("raw_content", d)
            self.assertIn("raw_reasoning", d)
            self.assertIn("tool_trace", d)
            self.assertIn("request", d)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
