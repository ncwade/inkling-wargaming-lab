#!/usr/bin/env python3
"""Zero-harness-dependency standalone evaluator for OpenAI-compatible staff models."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request


@dataclass
class CaseGrade:
    case_id: str
    passed: bool
    json_valid: bool
    missing_keys: list[str]
    entity_recall: float | None
    recalled_entities: list[str]
    missed_entities: list[str]
    out_of_scope_entities: list[str]
    forbidden_hits: list[str]
    finish_reason: str
    completion_tokens: int
    prompt_tokens: int
    latency_ms: float
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "json_valid": self.json_valid,
            "missing_keys": self.missing_keys,
            "entity_recall": self.entity_recall,
            "recalled_entities": self.recalled_entities,
            "missed_entities": self.missed_entities,
            "out_of_scope_entities": self.out_of_scope_entities,
            "forbidden_hits": self.forbidden_hits,
            "finish_reason": self.finish_reason,
            "completion_tokens": self.completion_tokens,
            "prompt_tokens": self.prompt_tokens,
            "latency_ms": round(self.latency_ms, 2),
            "errors": self.errors,
        }


def load_suite(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if not isinstance(obj, dict) or "id" not in obj or "messages" not in obj:
                raise ValueError(f"{path}:{idx}: case must be a JSON object with 'id' and 'messages'")
            cases.append(obj)
    if not cases:
        raise ValueError(f"{path}: suite is empty")
    return cases


def extract_cited_entities(parsed: Any) -> set[str]:
    """Collect entity/unit/observation IDs from structured staff/order JSON payloads."""
    found: set[str] = set()
    if isinstance(parsed, dict):
        for key in ("entity_ids",):
            vals = parsed.get(key)
            if isinstance(vals, list):
                for item in vals:
                    if isinstance(item, str) and item.strip():
                        found.add(item.strip())
        for key in ("target_unit_id", "target_observation_id", "entity_id"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                found.add(val.strip())
        for v in parsed.values():
            if isinstance(v, (dict, list)):
                found.update(extract_cited_entities(v))
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, (dict, list)):
                found.update(extract_cited_entities(item))
    return found


def grade_completion(
    case: dict[str, Any],
    content: str,
    *,
    finish_reason: str = "stop",
    completion_tokens: int = 0,
    prompt_tokens: int = 0,
    latency_ms: float = 0.0,
    max_completion_tokens: int | None = None,
) -> CaseGrade:
    errors: list[str] = []
    parsed: Any = None
    json_valid = False
    try:
        parsed = json.loads(content)
        json_valid = isinstance(parsed, dict)
        if not json_valid:
            errors.append("top_level_not_object")
    except Exception as exc:
        errors.append(f"json_parse_error:{exc}")

    required_keys = [str(k) for k in case.get("required_keys", [])]
    missing_keys: list[str] = []
    if isinstance(parsed, dict):
        for k in required_keys:
            if k not in parsed:
                missing_keys.append(k)
    elif required_keys:
        missing_keys = list(required_keys)
    if missing_keys:
        errors.append(f"missing_keys:{','.join(missing_keys)}")

    cited = extract_cited_entities(parsed) if parsed is not None else set()
    expected = [str(x) for x in case.get("expected_entity_ids", [])]
    recalled: list[str] = []
    missed: list[str] = []
    entity_recall: float | None = None
    if expected:
        for eid in expected:
            if eid in cited or re.search(rf"(?<![A-Za-z0-9_-]){re.escape(eid)}(?![A-Za-z0-9_-])", content):
                recalled.append(eid)
            else:
                missed.append(eid)
        entity_recall = len(recalled) / len(expected)
        if missed:
            errors.append(f"missed_entities:{','.join(missed)}")

    allowed = case.get("allowed_entity_ids")
    out_of_scope: list[str] = []
    if isinstance(allowed, list):
        allowed_set = {str(x) for x in allowed}
        out_of_scope = sorted(e for e in cited if e not in allowed_set)
        if out_of_scope:
            errors.append(f"out_of_scope_entities:{','.join(out_of_scope)}")

    lowered = content.lower()
    forbidden_hits: list[str] = []
    for term in case.get("forbidden_substrings", []):
        t = str(term)
        if t.lower() in lowered:
            forbidden_hits.append(t)
    if forbidden_hits:
        errors.append(f"forbidden_substrings:{','.join(forbidden_hits)}")

    if finish_reason == "length":
        errors.append("truncated_length")
    tok_cap = case.get("max_completion_tokens", max_completion_tokens)
    if isinstance(tok_cap, int) and tok_cap > 0 and completion_tokens > tok_cap:
        errors.append(f"completion_tokens_exceeded:{completion_tokens}>{tok_cap}")

    return CaseGrade(
        case_id=str(case["id"]),
        passed=(len(errors) == 0),
        json_valid=json_valid,
        missing_keys=missing_keys,
        entity_recall=entity_recall,
        recalled_entities=recalled,
        missed_entities=missed,
        out_of_scope_entities=out_of_scope,
        forbidden_hits=forbidden_hits,
        finish_reason=finish_reason,
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        latency_ms=latency_ms,
        errors=errors,
    )


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * pct
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def call_chat_completions(
    base_url: str,
    model: str,
    case: dict[str, Any],
    *,
    api_key: str | None = None,
    max_tokens: int = 2048,
    reasoning_effort: str = "low",
    timeout: float = 180.0,
) -> tuple[str, str, int, int, float]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": case["messages"],
        "max_tokens": int(case.get("max_completion_tokens") or max_tokens),
        "temperature": 0.0,
    }
    effort = str(case.get("reasoning_effort") or reasoning_effort)
    if effort:
        payload["reasoning_effort"] = effort
    if "response_format" in case:
        payload["response_format"] = case["response_format"]
    elif "json_schema" in case:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "eval_response", "strict": True, "schema": case["json_schema"]},
        }

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    latency_ms = (time.monotonic() - t0) * 1000.0
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    finish_reason = str(choice.get("finish_reason") or "stop")
    usage = body.get("usage") or {}
    return (
        content,
        finish_reason,
        int(usage.get("completion_tokens") or 0),
        int(usage.get("prompt_tokens") or 0),
        latency_ms,
    )


def summarize_grades(grades: list[CaseGrade]) -> dict[str, Any]:
    latencies = sorted(g.latency_ms for g in grades)
    recalls = [g.entity_recall for g in grades if g.entity_recall is not None]
    passed = sum(1 for g in grades if g.passed)
    return {
        "total": len(grades),
        "passed": passed,
        "failed": len(grades) - passed,
        "pass_rate": round(passed / max(1, len(grades)), 4),
        "mean_entity_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "out_of_scope_cases": sum(1 for g in grades if g.out_of_scope_entities),
        "forbidden_hit_cases": sum(1 for g in grades if g.forbidden_hits),
        "latency_p50_ms": round(percentile(latencies, 0.50), 2),
        "latency_p95_ms": round(percentile(latencies, 0.95), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone OpenAI-compatible wargame model evaluator.")
    parser.add_argument("--suite", type=Path, required=True, help="Path to frozen eval JSONL suite")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:18080"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--model", default="inkling-2-mini-wargaming")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--out-file", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate suite format and exit without API calls")
    args = parser.parse_args(argv)

    cases = load_suite(args.suite)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "suite": str(args.suite),
                    "cases": len(cases),
                    "case_ids": [c["id"] for c in cases],
                },
                indent=2,
            )
        )
        return 0

    grades: list[CaseGrade] = []
    for case in cases:
        try:
            content, finish_reason, comp_tok, prompt_tok, lat_ms = call_chat_completions(
                args.base_url,
                args.model,
                case,
                api_key=args.api_key or None,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                timeout=args.timeout,
            )
            grade = grade_completion(
                case,
                content,
                finish_reason=finish_reason,
                completion_tokens=comp_tok,
                prompt_tokens=prompt_tok,
                latency_ms=lat_ms,
                max_completion_tokens=args.max_tokens,
            )
        except Exception as exc:
            grade = CaseGrade(
                case_id=str(case["id"]),
                passed=False,
                json_valid=False,
                missing_keys=[],
                entity_recall=0.0 if case.get("expected_entity_ids") else None,
                recalled_entities=[],
                missed_entities=[str(x) for x in case.get("expected_entity_ids", [])],
                out_of_scope_entities=[],
                forbidden_hits=[],
                finish_reason="error",
                completion_tokens=0,
                prompt_tokens=0,
                latency_ms=0.0,
                errors=[f"request_error:{exc}"],
            )
        grades.append(grade)
        status = "PASS" if grade.passed else f"FAIL({';'.join(grade.errors)})"
        print(f"[{grade.case_id}] {status} tok={grade.completion_tokens} lat={grade.latency_ms:.0f}ms", flush=True)

    summary = summarize_grades(grades)
    report = {
        "suite": str(args.suite),
        "model": args.model,
        "base_url": args.base_url,
        "summary": summary,
        "results": [g.to_dict() for g in grades],
    }
    if args.out_file is not None:
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
