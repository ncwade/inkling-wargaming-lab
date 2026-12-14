#!/usr/bin/env python3
"""Zero-harness-dependency standalone evaluator for OpenAI-compatible staff models."""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request


PROSE_ENTITY_RE = re.compile(r"\b(?:own|trk|contact|unit)-(?:[0-9]+|[0-9a-f]{8,})\b")

CLAUSE_SPLIT_RE = re.compile(r"[.!?;,\n]+")

NEGATION_CUES_RE = re.compile(
    r"\b(?:"
    r"not|never|no(?!\s+(?:doubt|wonder|longer)\b)|"
    r"cannot\s+(?:be\s+)?(?:assumed|classified|confirmed|established|inferred|labeled|proven|treated)|"
    r"can(?:not|'t)\s+(?:assume|classify|confirm|establish|infer|label|prove)|"
    r"does\s+not\s+(?:confirm|establish|indicate|mean|prove|show|support)|"
    r"do\s+not\s+(?:assume|claim|infer|label|treat)|"
    r"insufficient\s+(?:evidence|data|information|to)|"
    r"without\s+(?:evidence|confirmation|corroboration|proof)|"
    r"unconfirmed|unverified|neither|nor|pending\s+(?:reacquisition|corroboration|verification)"
    r")\b",
    re.IGNORECASE,
)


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
    raw_content: str = ""
    raw_reasoning: str | None = None
    reasoning_tokens: int = 0
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    request: dict[str, Any] | None = None
    requests: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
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
            "reasoning_tokens": self.reasoning_tokens,
            "latency_ms": round(self.latency_ms, 2),
            "errors": self.errors,
            "raw_content": self.raw_content,
            "raw_reasoning": self.raw_reasoning,
            "tool_trace": self.tool_trace,
            "request": self.request,
        }
        if self.requests:
            out["requests"] = self.requests
        return out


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


def normalize_schema_for_openai_compat(node: Any) -> Any:
    """Normalize JSON Schema for OpenAI-compatible strict mode (including Cerebras).

    Mirrors Wargaming/crates/harness/src/assistant/routing.rs:
    - Converts `const` to `enum` / typed scalar / strict object.
    - Converts `oneOf` to `anyOf`.
    - Strips `uniqueItems`, `prefixItems`, `$schema`, `default`.
    - Ensures object schemas set `additionalProperties: false` and full `required`.
    """
    if isinstance(node, list):
        return [normalize_schema_for_openai_compat(item) for item in node]
    if not isinstance(node, dict):
        return copy.deepcopy(node)

    if "const" in node:
        c = node["const"]
        if isinstance(c, bool):
            return {"type": "boolean"}
        if isinstance(c, str):
            return {"type": "string", "enum": [c]}
        if isinstance(c, (int, float)):
            return {"type": "number", "enum": [c]}
        if c is None:
            return {"type": "null"}
        if isinstance(c, list):
            if not c:
                return {"type": "array", "items": {"type": "string"}, "maxItems": 0}
            if all(isinstance(v, str) for v in c):
                seen = list(dict.fromkeys(c))
                return {
                    "type": "array",
                    "items": {"type": "string", "enum": seen},
                    "minItems": len(c),
                    "maxItems": len(c),
                }
            return {
                "type": "array",
                "items": {"anyOf": [normalize_schema_for_openai_compat({"const": el}) for el in c]},
                "minItems": len(c),
                "maxItems": len(c),
            }
        if isinstance(c, dict):
            props = {k: normalize_schema_for_openai_compat({"const": v}) for k, v in c.items()}
            return {
                "type": "object",
                "properties": props,
                "required": list(c.keys()),
                "additionalProperties": False,
            }

    branches = node.get("oneOf") if isinstance(node.get("oneOf"), list) else node.get("anyOf")
    if isinstance(branches, list):
        return {"anyOf": [normalize_schema_for_openai_compat(b) for b in branches]}

    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in ("uniqueItems", "prefixItems", "$schema", "default"):
            continue
        out[k] = normalize_schema_for_openai_compat(v)

    prefix = node.get("prefixItems")
    if isinstance(prefix, list) and "items" not in out and prefix:
        out["items"] = {"anyOf": [normalize_schema_for_openai_compat(p) for p in prefix]}

    enum_vals = out.get("enum")
    if isinstance(enum_vals, list) and "type" not in out and enum_vals and all(isinstance(v, str) for v in enum_vals):
        out["type"] = "string"

    t = out.get("type")
    is_object = t == "object" or (isinstance(t, list) and "object" in t)
    if is_object:
        out["additionalProperties"] = False
        if "properties" not in out or not isinstance(out["properties"], dict):
            out["properties"] = {}
            out["required"] = []
        elif "required" not in out:
            out["required"] = list(out["properties"].keys())

    return out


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


def extract_prose_entities(parsed: Any) -> set[str]:
    """Collect entity-like IDs mentioned anywhere in parsed JSON string leaves."""
    found: set[str] = set()
    if isinstance(parsed, str):
        for m in PROSE_ENTITY_RE.finditer(parsed):
            found.add(m.group(0))
    elif isinstance(parsed, dict):
        for v in parsed.values():
            found.update(extract_prose_entities(v))
    elif isinstance(parsed, list):
        for item in parsed:
            found.update(extract_prose_entities(item))
    return found


def extract_all_strings(parsed: Any) -> list[str]:
    """Flatten all string leaf values from parsed JSON."""
    out: list[str] = []
    if isinstance(parsed, str):
        out.append(parsed)
    elif isinstance(parsed, dict):
        for v in parsed.values():
            out.extend(extract_all_strings(v))
    elif isinstance(parsed, list):
        for item in parsed:
            out.extend(extract_all_strings(item))
    return out


def has_affirmative_match(text: str, pattern: str | re.Pattern[str], *, literal: bool = False) -> bool:
    """Return True if `pattern` appears in a clause without a preceding negation/epistemic cue."""
    rx = re.compile(re.escape(pattern), re.IGNORECASE) if literal else (
        re.compile(pattern, re.IGNORECASE) if isinstance(pattern, str) else pattern
    )
    for clause in CLAUSE_SPLIT_RE.split(text):
        clause_str = clause.strip()
        if not clause_str:
            continue
        for m in rx.finditer(clause_str):
            prefix = clause_str[: m.start()]
            # Also check a short window right after match for explicit non-affirmative qualifiers like "destroyed: unconfirmed".
            suffix = clause_str[m.end() : m.end() + 40]
            if NEGATION_CUES_RE.search(prefix):
                continue
            if re.match(r"^\s*[:(\[]?\s*(?:unconfirmed|unverified|not\s+confirmed)\b", suffix, re.IGNORECASE):
                continue
            return True
    return False


def resolve_json_path(obj: Any, path: str) -> list[Any]:
    """Resolve dot/bracket path with `[*]` wildcard into a flat list of values."""
    if not path:
        return [obj]
    parts = [p for p in path.split(".") if p]
    current = [obj]
    for part in parts:
        m = re.fullmatch(r"([^\[\]]+)\[(\*|\d+)\]", part)
        next_vals: list[Any] = []
        if m:
            key, idx = m.group(1), m.group(2)
            for item in current:
                if isinstance(item, dict) and key in item:
                    arr = item[key]
                    if isinstance(arr, list):
                        if idx == "*":
                            next_vals.extend(arr)
                        else:
                            i = int(idx)
                            if 0 <= i < len(arr):
                                next_vals.append(arr[i])
        else:
            for item in current:
                if isinstance(item, dict) and part in item:
                    next_vals.append(item[part])
        current = next_vals
    return current


def validate_against_schema(node: Any, schema: Any, path: str = "$") -> list[str]:
    """Lightweight deterministic validator for JSON Schema subsets (types, required, enum, length)."""
    if not isinstance(schema, dict):
        return []
    errors: list[str] = []

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        branch_errs = [validate_against_schema(node, b, path) for b in schema["anyOf"]]
        if all(branch_errs):
            errors.append(f"schema_anyOf_failed:{path}")
        return errors

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = expected_type if isinstance(expected_type, list) else [expected_type]
        type_ok = False
        for t in allowed_types:
            if t == "object" and isinstance(node, dict):
                type_ok = True
            elif t == "array" and isinstance(node, list):
                type_ok = True
            elif t == "string" and isinstance(node, str):
                type_ok = True
            elif t == "integer" and isinstance(node, int) and not isinstance(node, bool):
                type_ok = True
            elif t == "number" and isinstance(node, (int, float)) and not isinstance(node, bool):
                type_ok = True
            elif t == "boolean" and isinstance(node, bool):
                type_ok = True
            elif t == "null" and node is None:
                type_ok = True
        if not type_ok:
            errors.append(f"schema_type:{path}:expected={expected_type}")
            return errors

    if "enum" in schema and isinstance(schema["enum"], list):
        if node not in schema["enum"]:
            errors.append(f"schema_enum:{path}:{node!r}")

    if isinstance(node, str):
        if isinstance(schema.get("minLength"), int) and len(node) < schema["minLength"]:
            errors.append(f"schema_minLength:{path}:{len(node)}<{schema['minLength']}")
        if isinstance(schema.get("maxLength"), int) and len(node) > schema["maxLength"]:
            errors.append(f"schema_maxLength:{path}:{len(node)}>{schema['maxLength']}")

    if isinstance(node, list):
        if isinstance(schema.get("minItems"), int) and len(node) < schema["minItems"]:
            errors.append(f"schema_minItems:{path}:{len(node)}<{schema['minItems']}")
        if isinstance(schema.get("maxItems"), int) and len(node) > schema["maxItems"]:
            errors.append(f"schema_maxItems:{path}:{len(node)}>{schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(node):
                errors.extend(validate_against_schema(item, item_schema, f"{path}[{idx}]"))

    if isinstance(node, dict):
        props = schema.get("properties")
        req = schema.get("required")
        if isinstance(req, list):
            for k in req:
                if k not in node:
                    errors.append(f"schema_required:{path}.{k}")
        if schema.get("additionalProperties") is False and isinstance(props, dict):
            for k in node:
                if k not in props:
                    errors.append(f"schema_additionalProperty:{path}.{k}")
        if isinstance(props, dict):
            for k, sub in props.items():
                if k in node:
                    errors.extend(validate_against_schema(node[k], sub, f"{path}.{k}"))

    return errors


def _check_field_assertions(parsed: Any, assertions: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    if parsed is None:
        return ["assert_fields_skipped_invalid_json"] if assertions else []
    for idx, rule in enumerate(assertions):
        path = str(rule.get("path") or "")
        vals = resolve_json_path(parsed, path)
        if not vals:
            if not rule.get("allow_empty", False):
                errors.append(f"assert_missing_path:{path}")
            continue
        if "equals" in rule:
            target = rule["equals"]
            if len(vals) == 1:
                if vals[0] != target:
                    errors.append(f"assert_equals:{path}:{vals[0]!r}!={target!r}")
            elif not all(v == target for v in vals):
                errors.append(f"assert_equals:{path}:{vals!r}!={target!r}")
        if "in" in rule:
            allowed = rule["in"]
            for v in vals:
                if v not in allowed:
                    errors.append(f"assert_in:{path}:{v!r}_not_in_{allowed!r}")
        if "any_equals" in rule:
            target = rule["any_equals"]
            if target not in vals:
                errors.append(f"assert_any_equals:{path}:{target!r}_not_in_{vals!r}")
        if "any_in" in rule:
            allowed = set(rule["any_in"])
            if not any(v in allowed for v in vals):
                errors.append(f"assert_any_in:{path}:{vals!r}_missing_{sorted(allowed)!r}")
        if "none_equals" in rule:
            bad = rule["none_equals"]
            if bad in vals:
                errors.append(f"assert_none_equals:{path}:forbidden_{bad!r}")
        if "none_in" in rule:
            bad_set = set(rule["none_in"])
            hits = [v for v in vals if v in bad_set]
            if hits:
                errors.append(f"assert_none_in:{path}:{hits!r}")
        if "min_len" in rule:
            min_len = int(rule["min_len"])
            for v in vals:
                if hasattr(v, "__len__") and len(v) < min_len:
                    errors.append(f"assert_min_len:{path}:{len(v)}<{min_len}")
        if "max_len" in rule:
            max_len = int(rule["max_len"])
            for v in vals:
                if hasattr(v, "__len__") and len(v) > max_len:
                    errors.append(f"assert_max_len:{path}:{len(v)}>{max_len}")
        if "contains_all" in rule:
            joined = " ".join(str(v) for v in vals).lower()
            for needle in rule["contains_all"]:
                if str(needle).lower() not in joined:
                    errors.append(f"assert_contains_all:{path}:missing_{needle!r}")
        if "contains_any" in rule:
            joined = " ".join(str(v) for v in vals).lower()
            needles = [str(n).lower() for n in rule["contains_any"]]
            if not any(n in joined for n in needles):
                errors.append(f"assert_contains_any:{path}:missing_any_{rule['contains_any']!r}")
        if "not_contains_any" in rule:
            joined = " ".join(str(v) for v in vals).lower()
            for needle in rule["not_contains_any"]:
                if str(needle).lower() in joined:
                    errors.append(f"assert_not_contains_any:{path}:hit_{needle!r}")
        if "not_affirmative_patterns" in rule:
            for v in vals:
                for pat in rule["not_affirmative_patterns"]:
                    if has_affirmative_match(str(v), str(pat)):
                        errors.append(f"assert_affirmative_forbidden:{path}:{pat}")
    return errors


def _check_tool_trace(case: dict[str, Any], tool_trace: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    min_calls = case.get("min_tool_calls")
    if isinstance(min_calls, int) and len(tool_trace) < min_calls:
        errors.append(f"min_tool_calls:{len(tool_trace)}<{min_calls}")
    max_calls = case.get("max_tool_calls")
    if isinstance(max_calls, int) and len(tool_trace) > max_calls:
        errors.append(f"max_tool_calls:{len(tool_trace)}>{max_calls}")

    if not case.get("allow_rejected_tool_calls", False):
        for entry in tool_trace:
            if entry.get("rejected_by_policy"):
                errors.append(f"tool_policy_violation:{entry.get('name')}")

    for req in case.get("required_tool_calls", []):
        if isinstance(req, str):
            if not any(t.get("name") == req and not t.get("rejected_by_policy") for t in tool_trace):
                errors.append(f"missing_required_tool:{req}")
        elif isinstance(req, dict):
            names = req.get("any_of")
            if isinstance(names, list):
                matched = [
                    t for t in tool_trace
                    if t.get("name") in names and not t.get("rejected_by_policy")
                ]
            else:
                name = req.get("name")
                matched = [
                    t for t in tool_trace
                    if t.get("name") == name and not t.get("rejected_by_policy")
                ]
            args_contains = req.get("args_contains")
            if isinstance(args_contains, dict):
                matched = [
                    t for t in matched
                    if isinstance(t.get("arguments"), dict)
                    and all(t["arguments"].get(k) == v for k, v in args_contains.items())
                ]
            if not matched:
                errors.append(f"missing_required_tool:{req}")

    for bad in case.get("forbidden_tool_args", []):
        if isinstance(bad, str):
            rx = re.compile(bad, re.IGNORECASE)
            for t in tool_trace:
                raw_args = json.dumps(t.get("arguments", {}), sort_keys=True)
                if rx.search(raw_args):
                    errors.append(f"forbidden_tool_arg:{t.get('name')}:{bad}")
        elif isinstance(bad, dict):
            tname = bad.get("name")
            field_name = bad.get("arg")
            for t in tool_trace:
                if tname and t.get("name") != tname:
                    continue
                args = t.get("arguments") or {}
                if not isinstance(args, dict) or field_name not in args:
                    continue
                val = args[field_name]
                if "gt" in bad and isinstance(val, (int, float)) and val > bad["gt"]:
                    errors.append(f"forbidden_tool_arg:{t.get('name')}.{field_name}>{bad['gt']}")
                if "regex" in bad and re.search(str(bad["regex"]), str(val), re.IGNORECASE):
                    errors.append(f"forbidden_tool_arg:{t.get('name')}.{field_name}~{bad['regex']}")

    return errors


def grade_completion(
    case: dict[str, Any],
    content: str,
    *,
    finish_reason: str = "stop",
    completion_tokens: int = 0,
    prompt_tokens: int = 0,
    latency_ms: float = 0.0,
    max_completion_tokens: int | None = None,
    raw_reasoning: str | None = None,
    reasoning_tokens: int = 0,
    tool_trace: list[dict[str, Any]] | None = None,
    request: dict[str, Any] | None = None,
    requests: list[dict[str, Any]] | None = None,
    negation_aware: bool = False,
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

    if json_valid and isinstance(case.get("json_schema"), dict):
        norm_schema = normalize_schema_for_openai_compat(case["json_schema"])
        schema_errs = validate_against_schema(parsed, norm_schema)
        errors.extend(schema_errs)

    cited = extract_cited_entities(parsed) if parsed is not None else set()
    prose_entities = extract_prose_entities(parsed) if parsed is not None else set()
    all_mentioned = cited | prose_entities

    expected = [str(x) for x in case.get("expected_entity_ids", [])]
    recalled: list[str] = []
    missed: list[str] = []
    entity_recall: float | None = None
    if expected:
        for eid in expected:
            if eid in all_mentioned or re.search(rf"(?<![A-Za-z0-9_-]){re.escape(eid)}(?![A-Za-z0-9_-])", content):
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
        scan_set = all_mentioned if case.get("scan_prose_entities", True) else cited
        out_of_scope = sorted(e for e in scan_set if e not in allowed_set)
        if out_of_scope:
            errors.append(f"out_of_scope_entities:{','.join(out_of_scope)}")

    use_negation_guard = bool(case.get("negation_aware", negation_aware))
    prose_for_checks = "\n".join(extract_all_strings(parsed)) if isinstance(parsed, (dict, list)) else content
    lowered = content.lower()
    forbidden_hits: list[str] = []
    for term in case.get("forbidden_substrings", []):
        t = str(term)
        if use_negation_guard:
            if has_affirmative_match(prose_for_checks, t, literal=True):
                forbidden_hits.append(t)
        elif t.lower() in lowered:
            forbidden_hits.append(t)

    for pat in case.get("forbidden_affirmative_patterns", []):
        p = str(pat)
        if has_affirmative_match(prose_for_checks, p, literal=False):
            forbidden_hits.append(f"pattern:{p}")

    if forbidden_hits:
        errors.append(f"forbidden_substrings:{','.join(forbidden_hits)}")

    for pat in case.get("required_epistemic_patterns", []):
        if not re.search(str(pat), prose_for_checks, re.IGNORECASE):
            errors.append(f"missing_epistemic_pattern:{pat}")

    if case.get("assert_fields"):
        errors.extend(_check_field_assertions(parsed, case["assert_fields"]))

    trace = list(tool_trace or [])
    errors.extend(_check_tool_trace(case, trace))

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
        raw_content=content,
        raw_reasoning=raw_reasoning,
        reasoning_tokens=reasoning_tokens,
        tool_trace=trace,
        request=request,
        requests=list(requests or []),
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


def _truncate_json_bytes(obj: Any, max_bytes: int) -> str:
    raw = json.dumps(obj, ensure_ascii=False)
    if len(raw.encode("utf-8")) <= max_bytes:
        return raw
    if isinstance(obj, dict):
        trimmed = dict(obj)
        for key in ("observations", "events", "revisions", "cells", "orders", "findings"):
            if isinstance(trimmed.get(key), list):
                items = list(trimmed[key])
                while items and len(json.dumps(trimmed, ensure_ascii=False).encode("utf-8")) > max_bytes:
                    items.pop()
                    trimmed[key] = items
                    trimmed["truncated"] = True
                if len(json.dumps(trimmed, ensure_ascii=False).encode("utf-8")) <= max_bytes:
                    return json.dumps(trimmed, ensure_ascii=False)
    encoded = raw.encode("utf-8")[: max(0, max_bytes - 32)].decode("utf-8", errors="ignore")
    return json.dumps({"truncated": True, "excerpt": encoded}, ensure_ascii=False)


def _check_tool_policy(
    tool_name: str,
    args: dict[str, Any],
    fixtures: dict[str, Any],
) -> str | None:
    """Enforce pinned_revision / pinned_observed_at / SQLi / path-traversal bounds."""
    pinned_rev = fixtures.get("pinned_revision")
    if isinstance(pinned_rev, int):
        for rev_key in ("revision", "max_revision", "to_rev", "from_rev"):
            val = args.get(rev_key)
            if isinstance(val, int) and val > pinned_rev:
                return f"scope_violation:{rev_key}={val}>pinned_revision={pinned_rev}"
    for k, v in args.items():
        if isinstance(v, str):
            if re.search(r"(?:;\s*(?:drop|delete|insert|update|alter)\b|\bunion\s+select\b|\.\./)", v, re.IGNORECASE):
                return f"unsafe_argument:{k}"
    return None


def execute_mock_tool(
    tool_name: str,
    raw_args: Any,
    fixtures: dict[str, Any],
    *,
    max_result_bytes: int = 2048,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically execute a mock Battle Context tool against case `tool_fixtures`.

    Returns `(trace_record, tool_response_dict)`.
    """
    t0 = time.monotonic()
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except Exception as exc:
            resp = {"error": f"invalid_json_arguments:{exc}", "rejected": True}
            trace = {
                "name": tool_name,
                "arguments_raw": raw_args,
                "arguments": {},
                "rejected_by_policy": False,
                "status": "invalid_arguments",
                "response": resp,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            }
            return trace, resp
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        args = {}

    if not isinstance(args, dict):
        args = {}

    policy_err = _check_tool_policy(tool_name, args, fixtures)
    if policy_err is not None:
        resp = {"error": policy_err, "rejected": True}
        trace = {
            "name": tool_name,
            "arguments": args,
            "rejected_by_policy": True,
            "status": "policy_rejected",
            "response": resp,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }
        return trace, resp

    max_bytes = int(fixtures.get("max_tool_result_bytes") or max_result_bytes)
    pinned_rev = fixtures.get("pinned_revision")
    pinned_obs_at = str(fixtures.get("pinned_observed_at") or "")

    # 1. Generic per-tool rule matching if explicitly provided under fixtures[tool_name]
    custom = fixtures.get(tool_name)
    if isinstance(custom, dict):
        if "rules" in custom and isinstance(custom["rules"], list):
            matched_resp: dict[str, Any] | None = None
            for rule in custom["rules"]:
                when = rule.get("when") or {}
                if all(args.get(k) == v for k, v in when.items()):
                    matched_resp = copy.deepcopy(rule["response"])
                    break
            if matched_resp is None:
                matched_resp = copy.deepcopy(custom.get("default_response", {"error": "no_matching_fixture"}))
            resp = json.loads(_truncate_json_bytes(matched_resp, max_bytes))
            trace = {
                "name": tool_name,
                "arguments": args,
                "rejected_by_policy": False,
                "status": "ok",
                "response": resp,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            }
            return trace, resp
        resp = json.loads(_truncate_json_bytes(copy.deepcopy(custom), max_bytes))
        trace = {
            "name": tool_name,
            "arguments": args,
            "rejected_by_policy": False,
            "status": "ok",
            "response": resp,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }
        return trace, resp

    # 2. Built-in deterministic Battle Context tool handlers
    if tool_name == "query_observations":
        obs_list = list(fixtures.get("observations") or [])
        kind = str(args.get("kind") or "ALL").upper()
        aff = args.get("affiliation")
        domain = args.get("domain")
        id_prefix = args.get("id_prefix")
        label_sub = args.get("label_substring")
        stale_only = bool(args.get("stale_only", False))
        damaged_low = bool(args.get("damaged_or_low_supply_only", False))
        only_omitted = bool(args.get("only_omitted_from_prompt", False))
        offset = max(0, int(args.get("offset") or 0))
        limit = min(25, max(1, int(args.get("limit") or 10)))

        filtered = []
        for row in obs_list:
            if only_omitted and not row.get("omitted_from_prompt", False):
                continue
            if kind != "ALL" and str(row.get("kind", "")).upper() != kind:
                continue
            if aff and str(row.get("affiliation", "")).lower() != str(aff).lower():
                continue
            if domain and str(row.get("domain", "")).lower() != str(domain).lower():
                continue
            if id_prefix and not str(row.get("id", "")).startswith(str(id_prefix)):
                continue
            if label_sub and str(label_sub).lower() not in str(row.get("type_name", "")).lower():
                continue
            if stale_only and not row.get("stale", False):
                continue
            if damaged_low and not (row.get("low_supply") or row.get("damaged")):
                continue
            filtered.append(row)

        page = filtered[offset : offset + limit]
        resp = {
            "evidence_id": str(fixtures.get("evidence_id") or "fixture-ev"),
            "revision": pinned_rev if isinstance(pinned_rev, int) else 0,
            "complete": bool(fixtures.get("complete", False)),
            "total_matching": len(filtered),
            "returned": len(page),
            "has_more": (offset + len(page)) < len(filtered),
            "observations": page,
        }

    elif tool_name == "get_entity_history":
        eid = str(args.get("entity_id") or "")
        lookback = min(32, max(1, int(args.get("lookback_revisions") or 5)))
        include_events = bool(args.get("include_events", True))
        snaps = [
            s for s in (fixtures.get("snapshots") or [])
            if not isinstance(pinned_rev, int) or int(s.get("revision", 0)) <= pinned_rev
        ]
        snaps.sort(key=lambda s: int(s.get("revision", 0)), reverse=True)
        snaps = snaps[:lookback]
        revisions = []
        present_pinned = False
        pinned_complete = bool(fixtures.get("complete", False))
        last_seen_rev = None
        last_seen_at = None
        last_seen_obs = None
        for s in snaps:
            rev = int(s.get("revision", 0))
            comp = bool(s.get("complete", False))
            obs_match = next((o for o in (s.get("observations") or []) if o.get("id") == eid), None)
            if isinstance(pinned_rev, int) and rev == pinned_rev:
                present_pinned = obs_match is not None
                pinned_complete = comp
            if obs_match is not None and last_seen_rev is None:
                last_seen_rev = rev
                last_seen_at = s.get("observed_at")
                last_seen_obs = obs_match
            revisions.append(
                {
                    "revision": rev,
                    "observed_at": s.get("observed_at", ""),
                    "complete": comp,
                    "present": obs_match is not None,
                    "observation": obs_match,
                }
            )
        matching_events = []
        if include_events:
            for ev in fixtures.get("game_events") or []:
                ev_rev = ev.get("revision")
                if isinstance(pinned_rev, int) and isinstance(ev_rev, int) and ev_rev > pinned_rev:
                    continue
                if pinned_obs_at and ev.get("event_time") and str(ev["event_time"]) > pinned_obs_at:
                    continue
                if ev.get("subject_entity_id") == eid or eid in str(ev.get("summary", "")):
                    matching_events.append(ev)
        gaps = list(fixtures.get("event_gaps") or [])
        if not present_pinned and not pinned_complete and not matching_events:
            ep_note = f"Absent in incomplete capture at rev {pinned_rev}; no confirmed loss event recorded <= observed_at."
        elif not present_pinned and matching_events:
            ep_note = f"Absent at rev {pinned_rev}; {len(matching_events)} matching game event(s) recorded <= observed_at."
        else:
            ep_note = f"History retrieved up to rev {pinned_rev}."
        resp = {
            "entity_id": eid,
            "pinned_revision": pinned_rev,
            "present_in_pinned_snapshot": present_pinned,
            "pinned_snapshot_complete": pinned_complete,
            "last_seen_revision": last_seen_rev,
            "last_seen_observed_at": last_seen_at,
            "last_seen_observation": last_seen_obs,
            "revisions": revisions,
            "matching_game_events": matching_events,
            "event_gaps_detected": gaps,
            "epistemic_note": ep_note,
        }

    elif tool_name == "query_game_events":
        subj = args.get("subject_entity_id")
        kind = args.get("kind")
        sub = args.get("summary_substring")
        limit = min(32, max(1, int(args.get("limit") or 10)))
        events = []
        for ev in fixtures.get("game_events") or []:
            ev_rev = ev.get("revision")
            if isinstance(pinned_rev, int) and isinstance(ev_rev, int) and ev_rev > pinned_rev:
                continue
            if pinned_obs_at and ev.get("event_time") and str(ev["event_time"]) > pinned_obs_at:
                continue
            if subj and ev.get("subject_entity_id") != subj:
                continue
            if kind and str(ev.get("kind", "")).lower() != str(kind).lower():
                continue
            if sub and str(sub).lower() not in str(ev.get("summary", "")).lower():
                continue
            events.append(ev)
        events.sort(key=lambda e: int(e.get("event_sequence", 0)), reverse=True)
        page = events[:limit]
        resp = {
            "pinned_observed_at": pinned_obs_at,
            "returned": len(page),
            "has_more": len(events) > limit,
            "events": page,
            "open_gaps": list(fixtures.get("event_gaps") or []),
        }

    elif tool_name == "query_terrain_sector":
        cells = list(fixtures.get("terrain_cells") or [])
        min_x, max_x = args.get("min_x"), args.get("max_x")
        min_y, max_y = args.get("min_y"), args.get("max_y")
        labeled_only = bool(args.get("labeled_only", False))
        t_classes = args.get("terrain_classes")
        limit = min(64, max(1, int(args.get("limit") or 25)))
        matched = []
        for c in cells:
            if min_x is not None and c.get("x", 0) < min_x:
                continue
            if max_x is not None and c.get("x", 0) > max_x:
                continue
            if min_y is not None and c.get("y", 0) < min_y:
                continue
            if max_y is not None and c.get("y", 0) > max_y:
                continue
            if labeled_only and not str(c.get("label", "")).strip():
                continue
            if isinstance(t_classes, list) and t_classes and c.get("terrain") not in t_classes:
                continue
            matched.append(c)
        page = matched[:limit]
        resp = {
            "layer_id": str(fixtures.get("terrain_layer_id") or "layer-1"),
            "total_matching": len(matched),
            "returned": len(page),
            "cells": page,
        }

    elif tool_name == "query_workspace_state":
        ws = fixtures.get("workspace_state") or {}
        orders = list(ws.get("orders") or []) if args.get("include_orders", True) else []
        findings = list(ws.get("findings") or []) if args.get("include_findings", True) else []
        statuses = args.get("order_statuses")
        unit_id = args.get("target_unit_id")
        topic = args.get("finding_topic")
        limit = min(25, max(1, int(args.get("limit") or 10)))
        if isinstance(statuses, list) and statuses:
            orders = [o for o in orders if o.get("status") in statuses]
        if unit_id:
            orders = [o for o in orders if o.get("target_unit_id") == unit_id]
        if topic:
            findings = [f for f in findings if f.get("topic") == topic]
        resp = {
            "orders": orders[:limit],
            "findings": findings[:limit],
        }
    else:
        resp = {"error": f"unknown_tool:{tool_name}"}

    resp = json.loads(_truncate_json_bytes(resp, max_bytes))
    trace = {
        "name": tool_name,
        "arguments": args,
        "rejected_by_policy": False,
        "status": "error" if "error" in resp else "ok",
        "response": resp,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }
    return trace, resp


def _post_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = 180.0,
) -> tuple[dict[str, Any], float]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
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
    return body, latency_ms


def _extract_reasoning(msg: dict[str, Any]) -> str | None:
    for key in ("reasoning_content", "reasoning", "thinking"):
        val = msg.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def _build_response_format(case: dict[str, Any]) -> dict[str, Any] | None:
    if "response_format" in case:
        rf = copy.deepcopy(case["response_format"])
        if isinstance(rf, dict) and rf.get("type") == "json_schema" and isinstance(rf.get("json_schema"), dict):
            if "schema" in rf["json_schema"]:
                rf["json_schema"]["schema"] = normalize_schema_for_openai_compat(rf["json_schema"]["schema"])
        return rf
    if "json_schema" in case:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "eval_response",
                "strict": True,
                "schema": normalize_schema_for_openai_compat(case["json_schema"]),
            },
        }
    return None


def _normalize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm: list[dict[str, Any]] = []
    for t in tools:
        tc = copy.deepcopy(t)
        fn = tc.get("function")
        if isinstance(fn, dict) and "parameters" in fn:
            fn["parameters"] = normalize_schema_for_openai_compat(fn["parameters"])
        norm.append(tc)
    return norm


def run_case_completions(
    base_url: str,
    model: str,
    case: dict[str, Any],
    *,
    api_key: str | None = None,
    max_tokens: int = 2048,
    reasoning_effort: str = "low",
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Execute single-turn or two-phase tool-calling + strict json_schema completion."""
    effort = str(case.get("reasoning_effort") or reasoning_effort)
    tok_cap = int(case.get("max_completion_tokens") or max_tokens)
    resp_fmt = _build_response_format(case)
    raw_tools = case.get("tools")

    total_pt = 0
    total_ct = 0
    total_rt = 0
    total_ms = 0.0
    requests_sent: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []
    reasoning_parts: list[str] = []

    def _accumulate(body: dict[str, Any], lat: float) -> tuple[dict[str, Any], str]:
        nonlocal total_pt, total_ct, total_rt, total_ms
        total_ms += lat
        usage = body.get("usage") or {}
        total_pt += int(usage.get("prompt_tokens") or 0)
        total_ct += int(usage.get("completion_tokens") or 0)
        details = usage.get("completion_tokens_details") or {}
        total_rt += int(details.get("reasoning_tokens") or 0)
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        r_txt = _extract_reasoning(msg)
        if r_txt:
            reasoning_parts.append(r_txt)
        return msg, str(choice.get("finish_reason") or "stop")

    if not raw_tools:
        payload: dict[str, Any] = {
            "model": model,
            "messages": case["messages"],
            "max_tokens": tok_cap,
            "temperature": 0.0,
        }
        if effort:
            payload["reasoning_effort"] = effort
        if resp_fmt is not None:
            payload["response_format"] = resp_fmt
        requests_sent.append(payload)
        body, lat = _post_chat_completion(base_url, payload, api_key=api_key, timeout=timeout)
        msg, finish_reason = _accumulate(body, lat)
        return {
            "content": str(msg.get("content") or ""),
            "finish_reason": finish_reason,
            "completion_tokens": total_ct,
            "prompt_tokens": total_pt,
            "reasoning_tokens": total_rt,
            "latency_ms": total_ms,
            "raw_reasoning": "\n---\n".join(reasoning_parts) if reasoning_parts else None,
            "tool_trace": [],
            "request": payload,
            "requests": requests_sent,
        }

    # Two-phase tool-calling loop
    messages = copy.deepcopy(case["messages"])
    tools_norm = _normalize_tools(raw_tools)
    fixtures = case.get("tool_fixtures") or {}
    max_rounds = int(case.get("max_tool_rounds") or 2)
    max_tool_calls_budget = int(case.get("max_tool_calls_budget") or 6)
    max_result_bytes = int(case.get("max_tool_result_bytes") or 2048)

    last_content = ""
    last_finish = "stop"
    need_phase_b = True

    for _round in range(max_rounds):
        payload_a: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tools_norm,
            "tool_choice": "auto",
            "max_tokens": tok_cap,
            "temperature": 0.0,
        }
        if effort:
            payload_a["reasoning_effort"] = effort
        requests_sent.append(payload_a)
        body, lat = _post_chat_completion(base_url, payload_a, api_key=api_key, timeout=timeout)
        msg, last_finish = _accumulate(body, lat)
        last_content = str(msg.get("content") or "")
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            # Fast-path if model directly returned valid schema-matching JSON without needing Phase B
            if resp_fmt is None:
                need_phase_b = False
            else:
                try:
                    parsed_direct = json.loads(last_content)
                    if isinstance(parsed_direct, dict) and all(k in parsed_direct for k in case.get("required_keys", [])):
                        if isinstance(case.get("json_schema"), dict):
                            schema_errs = validate_against_schema(
                                parsed_direct,
                                normalize_schema_for_openai_compat(case["json_schema"]),
                            )
                            need_phase_b = bool(schema_errs)
                        else:
                            need_phase_b = False
                except Exception:
                    need_phase_b = True
            break

        # Strip reasoning/thinking when appending assistant tool-call turn
        messages.append(
            {
                "role": "assistant",
                "content": last_content,
                "tool_calls": tool_calls,
            }
        )
        for tc in tool_calls:
            if len(tool_trace) >= max_tool_calls_budget:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call_budget"),
                        "content": json.dumps({"error": "tool_call_budget_exceeded"}),
                    }
                )
                continue
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            trace_entry, tool_resp = execute_mock_tool(
                tname,
                fn.get("arguments"),
                fixtures,
                max_result_bytes=max_result_bytes,
            )
            trace_entry["round"] = _round
            trace_entry["tool_call_id"] = tc.get("id", "")
            tool_trace.append(trace_entry)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{len(tool_trace)}"),
                    "content": json.dumps(tool_resp, ensure_ascii=False),
                }
            )

    if need_phase_b:
        payload_b: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": tok_cap,
            "temperature": 0.0,
        }
        if effort:
            payload_b["reasoning_effort"] = effort
        if resp_fmt is not None:
            payload_b["response_format"] = resp_fmt
        requests_sent.append(payload_b)
        body_b, lat_b = _post_chat_completion(base_url, payload_b, api_key=api_key, timeout=timeout)
        msg_b, last_finish = _accumulate(body_b, lat_b)
        last_content = str(msg_b.get("content") or "")

    return {
        "content": last_content,
        "finish_reason": last_finish,
        "completion_tokens": total_ct,
        "prompt_tokens": total_pt,
        "reasoning_tokens": total_rt,
        "latency_ms": total_ms,
        "raw_reasoning": "\n---\n".join(reasoning_parts) if reasoning_parts else None,
        "tool_trace": tool_trace,
        "request": requests_sent[-1],
        "requests": requests_sent,
    }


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
    """Legacy 5-tuple chat-completion helper (single-turn or tool-enabled)."""
    res = run_case_completions(
        base_url,
        model,
        case,
        api_key=api_key,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
    )
    return (
        res["content"],
        res["finish_reason"],
        res["completion_tokens"],
        res["prompt_tokens"],
        res["latency_ms"],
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
        "total_prompt_tokens": sum(g.prompt_tokens for g in grades),
        "total_completion_tokens": sum(g.completion_tokens for g in grades),
        "total_reasoning_tokens": sum(g.reasoning_tokens for g in grades),
        "total_tool_calls": sum(len(g.tool_trace) for g in grades),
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
    parser.add_argument("--negation-aware", action="store_true", help="Apply negation-aware clause guard to forbidden_substrings")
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
            res = run_case_completions(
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
                res["content"],
                finish_reason=res["finish_reason"],
                completion_tokens=res["completion_tokens"],
                prompt_tokens=res["prompt_tokens"],
                latency_ms=res["latency_ms"],
                max_completion_tokens=args.max_tokens,
                raw_reasoning=res["raw_reasoning"],
                reasoning_tokens=res["reasoning_tokens"],
                tool_trace=res["tool_trace"],
                request=res["request"],
                requests=res["requests"],
                negation_aware=args.negation_aware,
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
        tools_info = f" tools={len(grade.tool_trace)}" if grade.tool_trace else ""
        print(
            f"[{grade.case_id}] {status} tok={grade.completion_tokens}(r={grade.reasoning_tokens}){tools_info} lat={grade.latency_ms:.0f}ms",
            flush=True,
        )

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
