---
base_model: thinkingmachines/Inkling-2-Mini
library_name: gguf
license: apache-2.0
tags:
  - inkling-2-mini
  - moe
  - gguf
  - qlora
  - dflash2
  - wargaming
  - llama-cpp
  - rocm
  - strix-halo
---

# Inkling-2-Mini-Wargaming (`sft1ep`, `Q4_K_M-UD`)

Fine-tuned **military staff & tactical operations model** built on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`26.4B` total / `~5B` effective active MoE with 24 physical layers and looped middle layers 6–17) for the open-source [Wargaming](https://github.com/ncwade/Wargaming) evidence harness across **Hex of Steel** and **Sea Power: Naval Combat in the Missile Age**.

Training, quantization, and evaluation pipelines live in [`ncwade/inkling-wargaming-lab`](https://github.com/ncwade/inkling-wargaming-lab).

---

## Model Artifacts

- **`Inkling-2-Mini-Pilot-SFT-Q4_K_M-UD.gguf`** (`17 GiB`, `5.56 BPW`) — Merged BF16 checkpoint quantized with `llama-quantize` (`Q4_K_M` MoE experts + `Q8_0` `attn_{q,k,v,output,gate}`, `token_embd.weight`, and `output.weight`).
- **`adapter/`** *(optional companion upload)* — Unmerged 4-bit QLoRA PEFT adapter (`r=16`, `lora_alpha=32`, `1.6 GiB`).

> **Why merged `Q4_K_M-UD` instead of runtime `--lora`?** Merging into BF16 and quantizing to `Q4_K_M-UD` removes runtime F16 LoRA overhead, cuts memory footprint so the model can **co-reside on a 62 GiB unified-memory machine alongside live Sea Power under Proton/DXVK**, and preserves compatibility with **`Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`** speculative decoding.

---

## Training Summary

- **Dataset:** `1,183` train rows (`reasoning_effort=none`: `752`, `low`: `431`) and `144` validation rows harvested from validator-filtered teacher + on-policy trajectories with strict zero-leakage partitioning against held-out Gate B scenarios.
- **Method:** 1-epoch 4-bit QLoRA SFT (`148` steps, `grad_accum=8`, `r=16`, `lora_alpha=32`, `405,110,784` trainable parameters / `1.51%`, `max_seq_len=6144`) using Unsloth `2026.11.12` + ROCm `7.2.4` on an AMD Ryzen AI MAX+ 395 / Radeon 8060S (Strix Halo `gfx1151`).
- **Losses:** `train_loss = 0.1025`, held-out `eval_loss = 0.06298`.

---

## Evaluation Highlights (`Q4_K_M-UD` + `DFlash2`)

### Frozen Regression Suites (`max_output_tokens <= 768`)

| Suite | Result | Latency | Tokens | Speedup vs. Unmerged Q8 + LoRA |
| :--- | :--- | :--- | :--- | :--- |
| `m4_heldout_openai_compat` (`off`) | **12/12 PASS** (`8/8` recall) | `83.3s` (`5.8–9.6s`) | `105–279` | **2.18x faster** |
| `m4_heldout_openai_compat` (`low`) | **12/12 PASS** (`8/8` recall) | `104.7s` (`7.2–11.8s`) | `160–326` | **1.95x faster** |
| `staff_quality_openai_compat` (`off`) | **23/23 PASS** | `129.4s` (`4.5–8.4s`) | — | **2.27x faster** |

### Live Sea Power DXVK Co-Residency (`11` Gate A + Unseen Gate B Tasks)

Evaluated on 62 GiB unified memory while *Sea Power* ran concurrently under Proton/DXVK (`--ctx-size 65536 --parallel 3 --spec-type draft-dflash2`):

- **Completion:** **11/11 `SUCCEEDED` (100%)**, `0` duplicate non-proposal topics, `<= 3` consolidated directives on order tasks (`2, 2, 1`), **`0` OOM/thrashing** (`46 GiB` used / `15 GiB` available).
- **Unseen Gate B Entity Grounding (7 tasks vs. `gemini-3.1-pro-preview` XO + `gemini-3-flash-preview` child baseline):**
  - XO unique entities cited: **25 vs. 15 (167% of reference)**
  - Child unique entities cited: **50/50 (100% of reference)**
- **DFlash2 Speculative Decoding:** **`0.59–0.86`** draft acceptance (`mean_len = 5.13–7.04` out of `n_max=7`), reaching **`51.7–58.0 tok/s`** single-slot XO decode.

---

## Serving with `llama.cpp` + `DFlash2`

```bash
llama-server \
  -m Inkling-2-Mini-Pilot-SFT-Q4_K_M-UD.gguf \
  --ctx-size 65536 \
  --parallel 3 \
  --flash-attn on \
  --jinja \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --spec-type draft-dflash2 \
  --model-draft Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf \
  --draft-max 7 \
  --draft-min 0 \
  --draft-p-min 0.0 \
  --host 127.0.0.1 \
  --port 8080
```

See [`train/models-preset.ini`](https://github.com/ncwade/inkling-wargaming-lab/blob/main/train/models-preset.ini) for the full `llama-server` router configuration.

---

## Intended Use & Limitations

- Built for structured JSON situation briefings, monitoring alerts, and draft tactical orders grounded strictly in fog-of-war-filtered observations from the Wargaming harness.
- Model outputs are **draft staff recommendations** validated by deterministic harness schemas; they do not execute game actions directly and are not intended as a general-purpose assistant outside structured wargame staff workflows.
