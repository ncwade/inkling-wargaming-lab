# inkling-wargaming-lab

Training, quantization, serving, and evaluation toolkit for customizing [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`26.4B` total / `~5B` effective active MoE) as a fog-of-war-strict military staff model for the [**Wargaming**](https://github.com/ncwade/Wargaming) evidence harness.

- **Published Weights (Hugging Face):** [**`ncwade/Inkling-2-Mini-Wargaming`**](https://huggingface.co/ncwade/Inkling-2-Mini-Wargaming) (`Inkling-2-Mini-Pilot-SFT-Q4_K_M-UD.gguf` + PEFT `adapter/`)

## Repository Layout

| Directory | Purpose |
| :--- | :--- |
| [`train/`](train/) | Generic ROCm 7.2.4 / Unsloth `gfx1151` container, 4-bit QLoRA SFT + exact two-pass attention-only DPO trainer (`train_qlora.py`), BF16 streaming merge (`merge_and_quantize.py`), `Q4_K_M-UD` quantization (`quantize_gguf.sh`), and `llama-server` + `DFlash2` router preset (`models-preset.ini`). |
| [`data/`](data/) | Rust-parity distillation builder (`build_pilot_dataset.py`), incremental playthrough harvester (`collect_playthrough_data.py`), deterministic session-grouped split builder (`train_splits.py`), and unit tests (`test_collect_playthrough_data.py`). |
| [`eval/`](eval/) | Zero-harness-dependency OpenAI-compatible evaluator (`eval_model_standalone.py` + `suites/sample_fow_smoke.jsonl`) and harness-targeted Gate A / Gate B / Hex of Steel evaluators (`eval_gate_b.py`, `eval_hos_draft_orders.py`, `harness_task_client.ts`). |
| [`reports/`](reports/) | Customization roadmap, model-role comparisons, Phase 0 Gate A, Phase 1 SFT Gate B, and Phase 2 attention-only DPO evaluation reports. |
| [`model-card/`](model-card/) | Hugging Face model card (`README.md`) for the promoted `Q4_K_M-UD` checkpoint. |
| [`scripts/`](scripts/) | Hugging Face Hub uploader (`upload_to_hf.py`). |

## Pairing with `Wargaming`

By default, scripts in `data/` and `eval/` look for the sibling checkout `../Wargaming` (or override via `WARGAMING_REPO` / `--harness-repo`):

```bash
git clone https://github.com/ncwade/Wargaming.git
git clone https://github.com/ncwade/inkling-wargaming-lab.git
```

Pure model evaluations in `eval/eval_model_standalone.py` require **zero** `Wargaming` binaries or SQLite captures — only Python 3 and an OpenAI-compatible `/v1/chat/completions` endpoint.

---

## Quickstart

### 1. Train & Quantize on AMD Strix Halo (ROCm 7.2.4)

Build the pinned container (`transformers==5.24.1` for `inkling2_loop`, `unsloth==2026.11.12`):

```bash
podman build -t inkling-rocm-unsloth:latest -f train/Containerfile train/
```

Run QLoRA SFT (and optional attention-only DPO with `--dpo-lora-scope attn`):

```bash
podman run --rm --device=/dev/kfd --device=/dev/dri \
  --group-add=keep-groups --security-opt seccomp=unconfined \
  -v ~/inkling-train/data:/data:ro \
  -v ~/inkling-train/outputs:/outputs \
  -v "$PWD/train:/scripts:ro" \
  -v ~/inkling-train/hf-cache:/root/.cache/huggingface \
  inkling-rocm-unsloth:latest \
  python3 /scripts/train_qlora.py \
    --stage sft \
    --sft-epochs 1.0 \
    --grad-accum 8 \
    --sft-lr 1e-4 \
    --max-seq-len 6144 \
    --data-dir /data \
    --output-dir /outputs/pilot
```

Merge to BF16 and quantize to `Q4_K_M-UD` (`~17 GiB`, preserving `DFlash2` speculative decoding):

```bash
podman run --rm --device=/dev/kfd --device=/dev/dri \
  --group-add=keep-groups --security-opt seccomp=unconfined \
  -v ~/inkling-train/outputs:/outputs \
  -v "$PWD/train:/scripts:ro" \
  -v ~/inkling-train/hf-cache:/root/.cache/huggingface \
  -v /path/to/llama-cpp-src:/llama-cpp:ro \
  inkling-rocm-unsloth:latest \
  python3 /scripts/merge_and_quantize.py \
    --adapter-dir /outputs/pilot/sft/adapter \
    --merged-dir /outputs/pilot/merged-bf16 \
    --bf16-gguf /outputs/pilot/merged-gguf/Inkling-2-Mini-Pilot-SFT-BF16.gguf

./train/quantize_gguf.sh \
  ~/inkling-train/outputs/pilot/merged-gguf/Inkling-2-Mini-Pilot-SFT-BF16.gguf \
  ~/inkling-train/outputs/pilot/merged-gguf/Inkling-2-Mini-Pilot-SFT-Q4_K_M-UD.gguf \
  16
```

### 2. Standalone Model Evaluation (Zero Harness Dependency)

```bash
python3 -B -m unittest -v eval/test_eval_model_standalone.py

python3 eval/eval_model_standalone.py \
  --suite eval/suites/sample_fow_smoke.jsonl \
  --base-url http://127.0.0.1:18080 \
  --model inkling-2-mini-wargaming
```

### 3. Harness End-to-End Gate A/B Evaluation

Requires built binaries (`cargo build --bin harness --bin dataset-tool`) and `web/node_modules` in `../Wargaming` (or `--harness-repo`):

```bash
python3 eval/eval_gate_b.py \
  --harness-repo ../Wargaming \
  --out-dir /tmp/gate-b-eval \
  --model inkling-2-mini-wargaming \
  --suite all

python3 eval/eval_hos_draft_orders.py \
  --harness-repo ../Wargaming \
  --model inkling-2-mini-wargaming
```

### 4. Collect Playthrough Corpus & Splits

```bash
python3 data/collect_playthrough_data.py \
  --harness-repo ../Wargaming \
  --scan-var \
  --out-dir var/training-corpus \
  --export-prompts \
  --build-train-splits

python3 -B -m unittest -v data/test_collect_playthrough_data.py
```

### 5. Publish to Hugging Face Hub

```bash
python3 scripts/upload_to_hf.py \
  --repo-id ncwade/Inkling-2-Mini-Wargaming \
  --gguf ~/inkling-train/outputs/pilot/merged-gguf/Inkling-2-Mini-Pilot-SFT-Q4_K_M-UD.gguf \
  --lora-dir ~/inkling-train/outputs/pilot/sft/adapter \
  --model-card model-card/README.md
```

---

## Reports

| Report | Scope & Outcome |
| :--- | :--- |
| [Customization Plan](reports/inkling-customization-plan.md) | Phase 0–3 customization, QLoRA, and DFlash2 serving roadmap. |
| [Model Role Comparison](reports/model-role-comparison.md) | Local `inkling-2-mini` vs. Gemini / Gemma Aperture baseline comparison. |
| [Phase 0 Gate A Results](reports/phase0-gate-a-results.md) | Pre-training harness fixes & Gate A baseline. |
| [Phase 1 SFT Gate B Results](reports/phase1-sft-gate-b-results.md) | Promoted `sft1ep` (`Q4_K_M-UD` + `DFlash2`): `12/12` + `23/23` frozen, `11/11` Gate A+B, live DXVK co-residency. |
| [Phase 2 `dpo-attn` Ablation](reports/phase2-dpo-attn-ablation-results.md) | Attention-only DPO mechanics (`0.0` MoE drift, `p50=0.709` DFlash2). |
| [Phase 2 v2 Blended DPO](reports/phase2-dpo-attn-v2-results.md) | Blended same-prompt + pilot `dpo-attn-v2` evaluation (held vs. `sft1ep`). |
| [`sft1ep` Post-Fix Eval & Full Blind Campaigns (2026-12-07)](reports/sft1ep-full-blind-campaigns-20261207.md) | Post-fix (`7a50021`) Gate A+B (`11/11`) & HoS `draft_orders` (`3/3`), plus blind multi-scenario campaigns across *Hunt for Belgrano*, *Carriers At War* (`25/25` cycles), *Battle of the Bulge* (`20/20` turns), and *Battle of Anzio* (`10/10` turns). |
| [Phase 2 v3 SFT Results (2026-12-07)](reports/phase2-v3-sft-results-20261207.md) | Held (`HOLD`): fixed `low` vs `none` mismatch identified after `m4_heldout` `low @ 768` (`8/12`) verbosity regression. |
| [Phase 2 v3 Attention-Only DPO v1 (2026-12-08)](reports/phase2-v3-dpo-attn-results-20261208.md) | Held (`HOLD`): attention-only DPO v1 restored `m4_heldout` `off` (`12/12`, `74.65s`) and `0.5179` DFlash2 (`p50=0.714`), with `m4_heldout` `low @ 768` at `9/12`. |
| [Phase 2 v3 Attention-Only DPO v2 (2026-12-09)](reports/phase2-v3-dpo-attn-v2-results-20261209.md) | Held (`HOLD`): low-conciseness DPO v2 lifted `m4_heldout` `low @ 768` to `11/12` (`municipal-index` truncated at `768`). |
| [**Phase 2 v3 Option A2 Clean SFT (2026-12-10, Promoted)**](reports/phase2-v3-a2-sft-results-20261210.md) | **PROMOTED & DEPLOYED (`inkling-2-mini-wargaming` in `tycho` router mode):** relabeled `341` zero-thinking rows to `none`, clearing `m4_heldout` `off`/`low` (`12/12` + `12/12`), `staff_quality` (`23/23`), Gate A+B (`11/11`, `39.9s` mean, Gate B `xo=36`), HoS `draft_orders` (`3/3`), and `0.5450` DFlash2 weighted acceptance. |
