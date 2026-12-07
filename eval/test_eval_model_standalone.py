#!/usr/bin/env python3
"""Unit tests for eval/eval_model_standalone.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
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


if __name__ == "__main__":
    unittest.main()
