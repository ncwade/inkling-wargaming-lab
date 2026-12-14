#!/usr/bin/env bash
# Prioritized A/B serving benchmark matrix for Inkling-2-Mini on tycho (AMD Strix Halo gfx1151).
# Run directly on tycho against a local llama-server binary, or use --dry-run to inspect commands.
set -euo pipefail

LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18082}"
BASE_URL="http://${HOST}:${PORT}"
MODEL_Q4KM="${MODEL_Q4KM:-/var/lib/llama-cpp/models/Inkling-2-Mini-Phase2-V3-A2-SFT-Q4_K_M-UD.gguf}"
MODEL_Q4KS="${MODEL_Q4KS:-/home/ncwade/inkling-train/outputs/phase2-v4/merged-gguf/Inkling-2-Mini-Phase2-V4-Q4_K_S-UD.gguf}"
DRAFT_MODEL="${DRAFT_MODEL:-/var/lib/llama-cpp/models/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf}"
MMPROJ_MODEL="${MMPROJ_MODEL:-/var/lib/llama-cpp/models/mmproj-F16.gguf}"
WARGAMING_REPO="${WARGAMING_REPO:-$HOME/Wargaming}"
OUT_ROOT="${OUT_ROOT:-/tmp/tycho-bench-$(date +%Y%m%d-%H%M%S)}"
DRY_RUN=0
CASE_FILTER="all"

usage() {
  cat <<'EOF'
Usage: bench_tycho_serving.sh [--dry-run] [--case <name|all>] [--out-dir <path>]

Cases:
  kv-prefix      Compare shared-prefix parallel=3 prefill vs cold-prefix prefill
  mmproj         Compare text-only model load vs global mmproj RAM & startup time
  ctx-size       Compare ctx-size 65536 vs 49152 vs 32768 memory & throughput
  xo-effort      Compare XO thinking_effort=off vs low via Wargaming m4_heldout / Gate A+B
  ubatch         Compare ubatch-size 512 vs 1024 vs 2048 under parallel=3 prefill
  threads        Compare threads 8 vs 12 for grammar-constrained throughput
  quant          Compare Q4_K_M-UD vs Q4_K_S-UD (throughput + DFlash2 acceptance)
  dflash2        Compare spec-type none vs DFlash2 (sampling, n-max, p-min)
  all            Run all cases sequentially
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --case) CASE_FILTER="${2:?missing case}"; shift 2 ;;
    --out-dir) OUT_ROOT="${2:?missing dir}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "$OUT_ROOT"
SERVER_PID=""

cleanup_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap cleanup_server EXIT

start_server() {
  local label="$1"
  shift
  local log_file="${OUT_ROOT}/${label}-server.log"
  local cmd=("$LLAMA_SERVER_BIN" --host "$HOST" --port "$PORT" "$@")
  echo "[$label] start: ${cmd[*]}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 0
  fi
  cleanup_server
  "${cmd[@]}" >"$log_file" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 90); do
    if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
      free -m | tee "${OUT_ROOT}/${label}-mem.txt"
      return 0
    fi
    sleep 1
  done
  echo "ERROR: llama-server failed to become healthy for $label (see $log_file)" >&2
  return 1
}

probe_parallel3() {
  local label="$1"
  local reasoning_effort="${2:-none}"
  local prefix_mode="${3:-shared}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[$label] probe_parallel3 effort=${reasoning_effort} prefix=${prefix_mode}"
    return 0
  fi
  python3 - "$BASE_URL" "$reasoning_effort" "$prefix_mode" "${OUT_ROOT}/${label}-probe.json" <<'PY'
import concurrent.futures, json, sys, time, urllib.request

base_url, effort, prefix_mode, out_path = sys.argv[1:5]
shared_ctx = " ".join(["Pinned evidence sector observation row alpha bravo charlie."] * 180)

def call_one(slot_idx: int):
    sys_msg = (
        f"You are staff role G{slot_idx}. Output concise JSON."
        if prefix_mode == "divergent"
        else f"Shared wargaming invariants.\nEvidence:\n{shared_ctx}"
    )
    usr_msg = (
        f"Evidence:\n{shared_ctx}\nRole G{slot_idx}: summarize gaps."
        if prefix_mode == "divergent"
        else f"Role G{slot_idx}: summarize gaps concisely."
    )
    payload = json.dumps({
        "model": "local",
        "temperature": 0.0,
        "max_tokens": 256,
        "reasoning_effort": effort,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": usr_msg},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    return {
        "slot": slot_idx,
        "wall_s": round(dt, 3),
        "usage": body.get("usage", {}),
        "timings": body.get("timings", {}),
    }

# Warm slot 0 when testing shared prefix cache hit, then fire 3 parallel slots
if prefix_mode == "shared":
    call_one(0)

t_wall0 = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    results = list(pool.map(call_one, [2, 3, 4]))
total_wall = round(time.monotonic() - t_wall0, 3)
summary = {"label": out_path, "prefix_mode": prefix_mode, "effort": effort, "wall_s": total_wall, "slots": results}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary))
PY
}

common_args=(
  --device ROCm0 -ngl 99 --fit off --flash-attn on --jinja
  --parallel 3 --batch-size 2048 --cache-ram 8192 --kv-unified
  --cache-type-k q8_0 --cache-type-v q8_0
)

dflash2_default=(
  --spec-type draft-dflash2 --spec-draft-model "$DRAFT_MODEL"
  --spec-draft-device ROCm0 --spec-draft-ngl 99
  --spec-draft-n-max 7 --spec-draft-n-min 0 --spec-draft-p-min 0.0
  --spec-draft-sampling probabilistic
)

should_run() { [[ "$CASE_FILTER" == "all" || "$CASE_FILTER" == "$1" ]]; }

if should_run "kv-prefix"; then
  start_server "kv_prefix" -m "$MODEL_Q4KM" --ctx-size 49152 --ubatch-size 1024 --threads 8 "${common_args[@]}" "${dflash2_default[@]}"
  probe_parallel3 "kv_prefix_divergent" "none" "divergent"
  probe_parallel3 "kv_prefix_shared" "none" "shared"
  cleanup_server
fi

if should_run "mmproj"; then
  start_server "mmproj_with" -m "$MODEL_Q4KM" --mmproj "$MMPROJ_MODEL" --ctx-size 49152 --ubatch-size 1024 --threads 8 "${common_args[@]}" "${dflash2_default[@]}"
  cleanup_server
  start_server "mmproj_none" -m "$MODEL_Q4KM" --ctx-size 49152 --ubatch-size 1024 --threads 8 "${common_args[@]}" "${dflash2_default[@]}"
  cleanup_server
fi

if should_run "ctx-size"; then
  for ctx in 65536 49152 32768; do
    start_server "ctx_${ctx}" -m "$MODEL_Q4KM" --ctx-size "$ctx" --ubatch-size 1024 --threads 8 "${common_args[@]}" "${dflash2_default[@]}"
    probe_parallel3 "ctx_${ctx}" "none" "shared"
    cleanup_server
  done
fi

if should_run "xo-effort"; then
  start_server "xo_effort" -m "$MODEL_Q4KM" --ctx-size 49152 --ubatch-size 1024 --threads 8 "${common_args[@]}" "${dflash2_default[@]}"
  for eff in off low; do
    echo "[xo-effort] running m4_heldout effort=${eff}"
    if [[ "$DRY_RUN" -eq 0 ]]; then
      (
        cd "$WARGAMING_REPO"
        HARNESS_EVAL_ENDPOINT="$BASE_URL" \
        HARNESS_EVAL_MODEL="local" \
        HARNESS_THINKING_EFFORT="$eff" \
        HARNESS_MAX_OUTPUT_TOKENS=768 \
        cargo test -p wargame-harness --locked m4_heldout_openai_compat -- --ignored --nocapture \
          >"${OUT_ROOT}/xo_effort_${eff}.log" 2>&1 || true
      )
    fi
  done
  cleanup_server
fi

if should_run "ubatch"; then
  for ub in 512 1024 2048; do
    start_server "ubatch_${ub}" -m "$MODEL_Q4KM" --ctx-size 49152 --ubatch-size "$ub" --threads 8 "${common_args[@]}" "${dflash2_default[@]}"
    probe_parallel3 "ubatch_${ub}" "none" "divergent"
    cleanup_server
  done
fi

if should_run "threads"; then
  for th in 8 12; do
    start_server "threads_${th}" -m "$MODEL_Q4KM" --ctx-size 49152 --ubatch-size 1024 --threads "$th" "${common_args[@]}" "${dflash2_default[@]}"
    probe_parallel3 "threads_${th}" "none" "shared"
    cleanup_server
  done
fi

if should_run "quant"; then
  start_server "quant_q4km" -m "$MODEL_Q4KM" --ctx-size 49152 --ubatch-size 1024 --threads 8 "${common_args[@]}" "${dflash2_default[@]}"
  probe_parallel3 "quant_q4km" "low" "shared"
  cleanup_server
  if [[ -f "$MODEL_Q4KS" || "$DRY_RUN" -eq 1 ]]; then
    start_server "quant_q4ks" -m "$MODEL_Q4KS" --ctx-size 49152 --ubatch-size 1024 --threads 8 "${common_args[@]}" "${dflash2_default[@]}"
    probe_parallel3 "quant_q4ks" "low" "shared"
    cleanup_server
  else
    echo "[quant] Skipping Q4_K_S-UD (not found at $MODEL_Q4KS)"
  fi
fi

if should_run "dflash2"; then
  start_server "dflash2_none" -m "$MODEL_Q4KM" --ctx-size 49152 --ubatch-size 1024 --threads 8 "${common_args[@]}" --spec-type none
  probe_parallel3 "dflash2_none" "low" "shared"
  cleanup_server

  for cfg in "probabilistic:7:0.0" "greedy:7:0.0" "greedy:5:0.05" "greedy:8:0.05" "probabilistic:7:0.10"; do
    IFS=":" read -r samp nmax pmin <<<"$cfg"
    tag="dflash2_${samp}_n${nmax}_p${pmin}"
    start_server "$tag" -m "$MODEL_Q4KM" --ctx-size 49152 --ubatch-size 1024 --threads 8 "${common_args[@]}" \
      --spec-type draft-dflash2 --spec-draft-model "$DRAFT_MODEL" \
      --spec-draft-device ROCm0 --spec-draft-ngl 99 \
      --spec-draft-n-max "$nmax" --spec-draft-n-min 0 --spec-draft-p-min "$pmin" \
      --spec-draft-sampling "$samp"
    probe_parallel3 "$tag" "low" "shared"
    cleanup_server
  done
fi

echo "Benchmark suite complete -> $OUT_ROOT"
