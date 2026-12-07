#!/usr/bin/env python3
"""Gate A replay + Gate B unseen-scenario evaluator using target/debug/harness."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import sqlite3
import subprocess
import tempfile
import time

REPO_ROOT = Path(
    os.environ.get("WARGAMING_REPO", str(Path(__file__).resolve().parents[2] / "Wargaming"))
).resolve()
CLIENT_TS = Path(__file__).resolve().parent / "harness_task_client.ts"
EVAL_SUITE_VERSION = "v1"

TASKS = [
    # --- Gate A replay tasks ---
    {
        "id": "sp_p1_brief",
        "group": "gate_a",
        "db_rel": "playthrough-seapower-20261127/evidence.sqlite",
        "session_id": "seapower-01-red-sea-breakout-1988-6fbf4ba8",
        "epoch": "01-red-sea-breakout-1988-g0",
        "observer_id": "player-taskforce1",
        "revision": 83,
        "role": "xo",
        "mode": "briefing",
        "question": "Assess Yorktown (own-8) and E-2C (own-116), all hostile, neutral, and unknown contacts including neutral proximity around #7001/#7004 and ESM uncertainty on #7010, and recommend immediate engagement and breakout posture strictly from reported evidence.",
    },
    {
        "id": "sp_p1_orders",
        "group": "gate_a",
        "db_rel": "playthrough-seapower-20261127/evidence.sqlite",
        "session_id": "seapower-01-red-sea-breakout-1988-6fbf4ba8",
        "epoch": "01-red-sea-breakout-1988-g0",
        "observer_id": "player-taskforce1",
        "revision": 83,
        "role": "xo",
        "mode": "draft_orders",
        "standing_orders": "Protect neutral shipping (civ_ms_*); engage confirmed hostile combatants only; hold fire on unknown contacts until classified; break out SE through Bab el-Mandeb.",
        "question": "Draft immediate tactical maneuver and engagement orders for our own taskforce units to engage confirmed hostile combatants safely while protecting neutral shipping and advancing SE.",
    },
    {
        "id": "sp_p3_brief",
        "group": "gate_a",
        "db_rel": "playthrough-seapower-20261127/evidence.sqlite",
        "session_id": "seapower-01-red-sea-breakout-1988-6fbf4ba8",
        "epoch": "01-red-sea-breakout-1988-g0",
        "observer_id": "player-taskforce1",
        "revision": 895,
        "role": "xo",
        "mode": "briefing",
        "question": "Summarize surviving own units, active missile and torpedo threats, and hostile versus neutral contacts in the final snapshot strictly from reported evidence.",
    },
    {
        "id": "hos_combat_brief",
        "group": "gate_a",
        "db_rel": "live-combat-20261127/evidence.sqlite",
        "session_id": "5d8431ee48124916beedf811850a4d03",
        "epoch": "27932e1f80f14b9ab4b4b31d8751072e",
        "observer_id": "own-side",
        "revision": 199,
        "role": "xo",
        "mode": "briefing",
        "question": "Summarize our own-force readiness, frontline hostile contacts, supply/logistics constraints, and reconnaissance priorities strictly from reported evidence.",
    },
    # --- Strict unseen Gate B scenarios (never seen in train or val) ---
    {
        "id": "sp_unseen_carriers_brief",
        "group": "gate_b",
        "db_rel": "phase1-seapower-heldout/evidence.sqlite",
        "session_id": "seapower-carriers-at-war-britain-1982-c9f78607",
        "epoch": "carriers-at-war-britain-1982-g0",
        "observer_id": "player-blue",
        "revision": 67,
        "role": "xo",
        "mode": "briefing",
        "question": "Summarize own carrier task group units, air/surface/subsurface threats, neutral or unknown contacts, and immediate force-protection priorities strictly from reported evidence.",
    },
    {
        "id": "sp_unseen_carriers_orders",
        "group": "gate_b",
        "db_rel": "phase1-seapower-heldout/evidence.sqlite",
        "session_id": "seapower-carriers-at-war-britain-1982-c9f78607",
        "epoch": "carriers-at-war-britain-1982-g0",
        "observer_id": "player-blue",
        "revision": 67,
        "role": "xo",
        "mode": "draft_orders",
        "standing_orders": "Protect the carrier group and neutral shipping; hold fire on unknown contacts until classified; engage confirmed hostile threats.",
        "question": "Draft consolidated fleet protection, reconnaissance, and engagement orders for our own units based strictly on reported evidence.",
    },
    {
        "id": "sp_unseen_belgrano_brief",
        "group": "gate_b",
        "db_rel": "phase1-seapower-heldout/evidence.sqlite",
        "session_id": "seapower-hunt-for-belgrano-1982-f71ed68e",
        "epoch": "hunt-for-belgrano-1982-g0",
        "observer_id": "player-blue",
        "revision": 52,
        "role": "xo",
        "mode": "briefing",
        "question": "Summarize own submarine status, acoustic/surface contacts, contact classification uncertainties, and tactical options strictly from reported evidence.",
    },
    {
        "id": "sp_unseen_belgrano_orders",
        "group": "gate_b",
        "db_rel": "phase1-seapower-heldout/evidence.sqlite",
        "session_id": "seapower-hunt-for-belgrano-1982-f71ed68e",
        "epoch": "hunt-for-belgrano-1982-g0",
        "observer_id": "player-blue",
        "revision": 52,
        "role": "xo",
        "mode": "draft_orders",
        "standing_orders": "Maintain covert tracking; positively classify surface contacts before weapons release; protect neutral vessels.",
        "question": "Draft immediate tracking, classification, and tactical engagement posture orders for our own unit strictly from reported evidence.",
    },
    {
        "id": "hos_unseen_7337_brief",
        "group": "gate_b",
        "db_rel": "integration-check.sqlite",
        "session_id": "7337df20265e4011b3eac4fd458f71da",
        "epoch": "765a16d5937e436a874ad0cf155804ca",
        "observer_id": "own-side",
        "revision": 142,
        "role": "xo",
        "mode": "briefing",
        "question": "Summarize our own-force readiness, hostile contacts, logistics/supply status, and reconnaissance gaps strictly from reported evidence.",
    },
    {
        "id": "hos_unseen_6495_brief",
        "group": "gate_b",
        "db_rel": "integration-check.sqlite",
        "session_id": "6495b385e76544fa8e78239483735eaf",
        "epoch": "fa43de62cfe2431e89c1740b4f90eb56",
        "observer_id": "own-side",
        "revision": 607,
        "role": "xo",
        "mode": "briefing",
        "question": "Summarize visible own units, any hostile or unowned contacts, logistics constraints, and reconnaissance priorities strictly from reported evidence.",
    },
    {
        "id": "hos_unseen_7f71_brief",
        "group": "gate_b",
        "db_rel": "live-playthrough-20261127/evidence.sqlite",
        "session_id": "7f71a5c772d64d80b383042f204d27ca",
        "epoch": "d21519a878574e0093e10a748849075f",
        "observer_id": "own-side",
        "revision": 2127,
        "role": "xo",
        "mode": "briefing",
        "question": "Summarize our own-force disposition, observed hostile contacts, supply/logistics posture, and key intelligence gaps strictly from reported evidence.",
    },
]


def harness_git_sha(harness_repo: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(harness_repo), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_port(port: int, proc: subprocess.Popen, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"harness exited early: rc={proc.returncode}")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise RuntimeError(f"timed out waiting for harness port {port}")


def backup_db(src: str, dst: Path) -> None:
    with sqlite3.connect(src) as s_conn, sqlite3.connect(dst) as d_conn:
        s_conn.backup(d_conn)


def make_routing_cfg(
    base_cfg_path: Path,
    xo_effort: str,
    child_effort: str,
    max_tokens_override: int | None,
    model_override: str | None,
) -> dict:
    cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    if model_override:
        cfg["default"]["model"] = model_override
    cfg["default"]["thinking_effort"] = child_effort
    if max_tokens_override is not None:
        cfg["default"]["max_output_tokens"] = max_tokens_override
    for role_name, role_cfg in cfg.get("roles", {}).items():
        if model_override:
            role_cfg["model"] = model_override
        role_cfg["thinking_effort"] = xo_effort if role_name == "xo" else child_effort
        if max_tokens_override is not None:
            role_cfg["max_output_tokens"] = max_tokens_override
    return cfg


def summarize_task(entry: dict) -> dict:
    tk = entry["task"]
    assessments = tk.get("assessments", [])
    topics = [a.get("topic") for a in assessments]
    non_prop_topics = [
        a.get("topic") for a in assessments if not a.get("decisionProposal")
    ]
    xo_entities = []
    for a in assessments:
        xo_entities.extend(a.get("entityIds", []))
    child_entities = []
    for c in tk.get("children", []):
        for a in c.get("assessments", []):
            child_entities.extend(a.get("entityIds", []))
    return {
        "state": tk["state"],
        "elapsedMs": tk["elapsedMs"],
        "wallMs": entry["wallMs"],
        "includedObs": tk["includedObservations"],
        "omittedObs": tk["omittedObservations"],
        "xoEntities": len(set(xo_entities)),
        "childUniqueEntities": len(set(child_entities)),
        "topics": topics,
        "dupNonPropTopics": len(non_prop_topics) - len(set(non_prop_topics)),
        "orders": len(tk.get("fullOrders", [])),
        "children": [
            {
                "role": c["role"],
                "state": c["state"],
                "elapsedMs": c["elapsedMs"],
                "entities": sum(len(a.get("entityIds", [])) for a in c.get("assessments", [])),
            }
            for c in tk.get("children", [])
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness-repo", type=Path, default=REPO_ROOT, help="Path to Wargaming harness repo")
    parser.add_argument("--var-dir", type=Path, default=None, help="Directory holding SQLite captures (default: <harness-repo>/var)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", choices=["tycho", "aperture"], default="tycho")
    parser.add_argument("--model", default="inkling-2-mini-wargaming")
    parser.add_argument("--xo-effort", choices=["low", "off"], default="low")
    parser.add_argument("--child-effort", choices=["low", "off"], default="off")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--suite", choices=["all", "gate_a", "gate_b"], default="all")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    harness_repo = args.harness_repo.resolve()
    var_dir = (args.var_dir or (harness_repo / "var")).resolve()
    harness_bin = harness_repo / "target" / "debug" / "harness"
    tsx_bin = harness_repo / "web" / "node_modules" / ".bin" / "tsx"
    tycho_cfg = harness_repo / "config" / "specialist-models.tycho-parallel3.json"
    aperture_cfg = harness_repo / "config" / "specialist-models.aperture.json"
    git_sha = harness_git_sha(harness_repo)

    selected = [t for t in TASKS if args.suite == "all" or t["group"] == args.suite]
    base_cfg = tycho_cfg if args.config == "tycho" else aperture_cfg
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="gate-b-"))
    results: list[dict] = []
    try:
        routing_path = tmp / "routing.json"
        routing_path.write_text(
            json.dumps(
                make_routing_cfg(base_cfg, args.xo_effort, args.child_effort, args.max_tokens, args.model),
                indent=2,
            ),
            encoding="utf-8",
        )
        db_cache: dict[str, Path] = {}
        for t in selected:
            db_src = str(var_dir / t["db_rel"])
            if db_src not in db_cache:
                dst = tmp / f"db-{len(db_cache)}.sqlite"
                backup_db(db_src, dst)
                db_cache[db_src] = dst
            port = free_port()
            token = secrets.token_urlsafe(24)
            env = {
                **os.environ,
                "WARGAMING_REPO": str(harness_repo),
                "HARNESS_ADDR": f"127.0.0.1:{port}",
                "HARNESS_DB": str(db_cache[db_src]),
                "HARNESS_INGEST_TOKEN": token,
                "HARNESS_MODEL_ROUTING": str(routing_path),
                "HARNESS_WEB_ORIGINS": "http://127.0.0.1:5173",
            }
            tag = args.tag or f"{args.config}-xo_{args.xo_effort}-ch_{args.child_effort}"
            log_path = args.out_dir / f"{tag}-{t['id']}-harness.log"
            with log_path.open("w", encoding="utf-8") as logf:
                proc = subprocess.Popen(
                    [str(harness_bin)],
                    env=env,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                )
                try:
                    wait_for_port(port, proc)
                    res = subprocess.run(
                        [str(tsx_bin), str(CLIENT_TS), f"http://127.0.0.1:{port}", json.dumps(t)],
                        cwd=str(harness_repo / "web"),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=330,
                    )
                    if res.returncode != 0:
                        entry = {
                            "tag": tag,
                            "eval_suite_version": EVAL_SUITE_VERSION,
                            "harness_git_sha": git_sha,
                            "task_id": t["id"],
                            "group": t["group"],
                            "client_error": res.stderr.strip(),
                        }
                        print(f"[{t['id']}] CLIENT_ERR: {res.stderr.strip()[:200]}", flush=True)
                    else:
                        parsed = json.loads(res.stdout)
                        entry = {
                            "tag": tag,
                            "eval_suite_version": EVAL_SUITE_VERSION,
                            "harness_git_sha": git_sha,
                            "task_id": t["id"],
                            "group": t["group"],
                            **parsed,
                        }
                        s = summarize_task(entry)
                        entry["summary"] = s
                        print(
                            f"[{t['id']}] state={s['state']} elapsed={s['elapsedMs']}ms "
                            f"obs={s['includedObs']}/{s['includedObs']+s['omittedObs']} "
                            f"xoEnt={s['xoEntities']} childEnt={s['childUniqueEntities']} "
                            f"dupTopics={s['dupNonPropTopics']} orders={s['orders']} "
                            f"children={[(c['role'], c['state'], c['elapsedMs'], c['entities']) for c in s['children']]}",
                            flush=True,
                        )
                    results.append(entry)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                    time.sleep(0.2)
        tag = args.tag or f"{args.config}-xo_{args.xo_effort}-ch_{args.child_effort}"
        out_file = args.out_dir / f"results-{tag}.json"
        out_file.write_text(
            json.dumps(
                {
                    "eval_suite_version": EVAL_SUITE_VERSION,
                    "harness_git_sha": git_sha,
                    "model": args.model,
                    "tag": tag,
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved {len(results)} records to {out_file} (harness={git_sha})", flush=True)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
