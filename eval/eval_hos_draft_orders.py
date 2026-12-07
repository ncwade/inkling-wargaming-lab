#!/usr/bin/env python3
"""Evaluate Hex of Steel draft_orders mode across 3 real captures."""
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
    {
        "id": "hos_combat_orders",
        "db_rel": "live-combat-20261127/evidence.sqlite",
        "session_id": "5d8431ee48124916beedf811850a4d03",
        "epoch": "27932e1f80f14b9ab4b4b31d8751072e",
        "observer_id": "own-side",
        "revision": 199,
        "role": "xo",
        "mode": "draft_orders",
        "standing_orders": "Hold defensible terrain, prioritize reconnaissance on unverified frontline contacts, and avoid unsupported overextension on low supply.",
        "question": "Draft consolidated operational movement, defense, and reconnaissance directives for our own units strictly from reported evidence.",
    },
    {
        "id": "hos_unseen_7337_orders",
        "db_rel": "integration-check.sqlite",
        "session_id": "7337df20265e4011b3eac4fd458f71da",
        "epoch": "765a16d5937e436a874ad0cf155804ca",
        "observer_id": "own-side",
        "revision": 142,
        "role": "xo",
        "mode": "draft_orders",
        "standing_orders": "Protect weak or exposed own units, avoid unverified assumptions about hostiles, and task targeted reconnaissance where gaps exist.",
        "question": "Draft consolidated tactical maneuver, security, and reconnaissance orders for our own units strictly from reported evidence.",
    },
    {
        "id": "hos_unseen_6495_orders",
        "db_rel": "integration-check.sqlite",
        "session_id": "6495b385e76544fa8e78239483735eaf",
        "epoch": "fa43de62cfe2431e89c1740b4f90eb56",
        "observer_id": "own-side",
        "revision": 607,
        "role": "xo",
        "mode": "draft_orders",
        "standing_orders": "Maintain coherent frontline cohesion, screen exposed flanks, and report logistics or reconnaissance priorities before committing reserves.",
        "question": "Draft consolidated frontline coordination and reconnaissance orders for our own units strictly from reported evidence.",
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness-repo", type=Path, default=REPO_ROOT, help="Path to Wargaming harness repo")
    parser.add_argument("--var-dir", type=Path, default=None, help="Directory holding SQLite captures (default: <harness-repo>/var)")
    parser.add_argument("--config", choices=["tycho", "aperture"], default="tycho")
    parser.add_argument("--model", default="inkling-2-mini-wargaming")
    parser.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "gate-b-sft-eval")
    args = parser.parse_args()

    harness_repo = args.harness_repo.resolve()
    var_dir = (args.var_dir or (harness_repo / "var")).resolve()
    harness_bin = harness_repo / "target" / "debug" / "harness"
    tsx_bin = harness_repo / "web" / "node_modules" / ".bin" / "tsx"
    tycho_cfg = harness_repo / "config" / "specialist-models.tycho-parallel3.json"
    aperture_cfg = harness_repo / "config" / "specialist-models.aperture.json"
    git_sha = harness_git_sha(harness_repo)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = tycho_cfg if args.config == "tycho" else aperture_cfg
    cfg = json.loads(base_cfg.read_text(encoding="utf-8"))
    cfg["default"]["model"] = args.model
    cfg["default"]["thinking_effort"] = "off"
    for role_name, role_cfg in cfg.get("roles", {}).items():
        role_cfg["model"] = args.model
        role_cfg["thinking_effort"] = "low" if role_name == "xo" else "off"

    tmp = Path(tempfile.mkdtemp(prefix="hos-orders-"))
    results = []
    try:
        routing_path = tmp / "routing.json"
        routing_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        db_cache: dict[str, Path] = {}
        for t in TASKS:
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
            log_path = out_dir / f"hos-orders-{t['id']}-harness.log"
            with log_path.open("w", encoding="utf-8") as logf:
                proc = subprocess.Popen([str(harness_bin)], env=env, stdout=logf, stderr=subprocess.STDOUT)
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
                        raise RuntimeError(f"{t['id']} client failed: {res.stderr.strip()}")
                    parsed = json.loads(res.stdout)
                    tk = parsed["task"]
                    assessments = tk.get("assessments", [])
                    non_prop = [a.get("topic") for a in assessments if not a.get("decisionProposal")]
                    dup_topics = len(non_prop) - len(set(non_prop))
                    orders = tk.get("fullOrders", [])
                    ch = [(c["role"], c["state"], c["elapsedMs"], len(c.get("assessments", []))) for c in tk.get("children", [])]
                    print(
                        f"=== {t['id']} state={tk['state']} elapsed={tk['elapsedMs']}ms "
                        f"obs={tk['includedObservations']}/{tk['includedObservations']+tk['omittedObservations']} "
                        f"dupTopics={dup_topics} orders={len(orders)} children={ch} ===",
                        flush=True,
                    )
                    for o in orders:
                        print(
                            f"  ORDER: title={o.get('title')!r} unit={o.get('targetUnitId')!r} "
                            f"label={o.get('targetUnitLabel')!r} target={o.get('targetObservationId')!r} "
                            f"dest={o.get('hasDestination')} kind={o.get('actionKind')} "
                            f"body={o.get('body', '')[:120]!r}",
                            flush=True,
                        )
                    results.append({
                        "eval_suite_version": EVAL_SUITE_VERSION,
                        "harness_git_sha": git_sha,
                        "task_id": t["id"],
                        **parsed,
                    })
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                    time.sleep(0.2)
        out_file = out_dir / "results-hos-draft-orders.json"
        out_file.write_text(
            json.dumps(
                {
                    "eval_suite_version": EVAL_SUITE_VERSION,
                    "harness_git_sha": git_sha,
                    "model": args.model,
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
