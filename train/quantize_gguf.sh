#!/usr/bin/env bash
# Quantize a merged BF16 Inkling-2-Mini GGUF to the Unsloth Dynamic Q4_K_M-UD recipe
# (Q4_K_M MoE experts + Q8_0 attention projections, token embeddings, and output head).
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: $0 <input-bf16.gguf> <output-q4_k_m-ud.gguf> [threads] [llama-quantize-bin]" >&2
  exit 2
fi

IN_GGUF="$1"
OUT_GGUF="$2"
THREADS="${3:-16}"
QUANT_BIN="${4:-${LLAMA_QUANTIZE_BIN:-llama-quantize}}"

if ! command -v "$QUANT_BIN" >/dev/null 2>&1 && [[ ! -x "$QUANT_BIN" ]]; then
  echo "ERROR: llama-quantize binary not found: $QUANT_BIN" >&2
  echo "Hint: set LLAMA_QUANTIZE_BIN or pass the store path as arg 4 (verified with llama-cpp b12818)." >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT_GGUF")"

exec "$QUANT_BIN" \
  --max-buffer-size 4096 \
  --output-tensor-type Q8_0 \
  --token-embedding-type Q8_0 \
  --tensor-type attn_q=q8_0 \
  --tensor-type attn_k=q8_0 \
  --tensor-type attn_v=q8_0 \
  --tensor-type attn_output=q8_0 \
  --tensor-type attn_gate=q8_0 \
  "$IN_GGUF" \
  "$OUT_GGUF" \
  Q4_K_M \
  "$THREADS"
