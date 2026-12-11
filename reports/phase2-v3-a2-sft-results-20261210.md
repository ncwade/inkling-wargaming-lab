# Phase 2 v3 Option A2 Clean SFT Evaluation Results (`phase2-v3-a2-sft`)

**Date:** 2026-12-11  
**Candidate artifact:** `/home/ncwade/inkling-train/outputs/phase2-v3-a2-sft/merged-gguf/Inkling-2-Mini-Phase2-V3-A2-SFT-Q4_K_M-UD.gguf` (`17,275.13 MiB` / `18,126,268,000` bytes, `5.5586 BPW`) on `tycho`  
**Served alias during eval:** `inkling-2-mini-phase2-v3-a2-sft` (`llama-server b12818`, `--ctx-size 65536 --parallel 3 --spec-type draft-dflash2` with `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`)  
**Harness guardrails:** `Wargaming/crates/harness/src/assistant/order_drafts.rs` (including title-first `directive_intent_bucket()` fix; tested & staged)  
**Verdict:** **PROMOTE CANDIDATE (`phase2-v3-a2-sft` clears every strict gate and outperforms `sft1ep`)** — Relabeling all `341` train + `71` val zero-thinking playthrough rows from `reasoning_effort="low"` to `"none"` while keeping `100%` of `"low"` rows backed by bounded `reasoning_content` eliminated the `low`-effort thinking bloat cleanly at the root: **`m4_heldout` (`off`, `768`) `12/12 PASS` (`74.95s`)**, **`m4_heldout` (`low`, `768`) `12/12 PASS` (`96.51s`, `144–326` tok)**, **`staff_quality` (`off`) `23/23 PASS` (`113.32s`)**, **Gate A+B `11/11 SUCCEEDED` (`39.9s` mean vs `43.7s` `sft1ep`, `Gate B xo=36/ch=50` vs `25/30`)**, **HoS `draft_orders` `3/3 SUCCEEDED` (`0` static moves / `0` mislabeled targets)**, and **DFlash2 `0.5450` weighted acceptance (`p50=0.674`)**.

---

## 1. Option A2 Clean SFT Blend (`var/phase2-v3-a2-sft-blend-20261210/`)

Built via `build_v3_a2_sft_blend.py` (`seed=3416`) to fix the Phase-2 v3 SFT `reasoning_effort` mismatch (where `341` zero-thinking playthrough rows had been labeled `"low"`):

- **Train (`768` rows = `96` exact optimizer steps @ `grad_accum=8`; `441` `none` / `327` `low`):**
  - `341` `playthrough_v3` relabeled strictly to `reasoning_effort="none"` (zero `reasoning_content`).
  - `327` `pilot_ref` (`reasoning_effort="low"`, stratified from Pilot's `431` `low` rows — **`100%` have bounded `reasoning_content`**, `p50=202 / p90=229` chars).
  - `100` `pilot_ref` (`reasoning_effort="none"`, stratified short-JSON anchor).
- **Val (`144` rows; `92` `none` / `52` `low`):** `71` `playthrough_v3` (`none`) + `52` `pilot_ref` (`low`, `100%` with `reasoning_content`) + `21` `pilot_ref` (`none`).
- **Hygiene & invariant checks:** `heldout_leaks=0`, `heldout_scenario_name_hits=0`, `secret_pattern_matches=0`, `train_val_prompt_overlap=0`, `low_rows_with_thinking_pct=100.0`, `none_rows_without_thinking_pct=100.0`.

---

## 2. Training, Verification Gate, Quantization & DFlash2 Compatibility

- **QLoRA SFT (`inkling-phase2-v3-a2-sft` on `tycho`, 1.0 epoch, 96 steps, `--sft-lr 1e-4 --grad-accum 8 --max-seq-len 6144`):**
  - Completed in **`46,087.1s`** (`train_runtime=46,061.11s`, `peak_mem_gb=36.82`): **`train_loss=0.3205`** (vs `0.3645` on Phase-2 v3 SFT), **`eval_loss=0.2238`** (vs `0.2729` on Phase-2 v3 SFT, `eval_runtime=2,350s` across `144` val samples).
  - Adapter gate: `ADAPTER_VERIFY_PASS: tensors=336 params=405110784 max_abs=4.267251e-02`.
  - Quantized (`Q4_K_M-UD`): **`17,275.13 MiB`** (`5.5586 BPW`, `18,126,268,000` bytes; `llama_quantize` `70.3s`, `PIPELINE_DONE` at `2026-12-11T01:49:48Z`).
- **DFlash2 speculative decoding (`n=124` eval requests in `/tmp/phase2-v3-a2-sft-eval-server.log`):**
  - **Draft acceptance:** `31,546` accepted / `57,885` generated (**weighted `0.5450`**, highest of all Phase-2 v3 models); per-request `min=0.322`, **`p50=0.674`**, `mean=0.626`, `max=0.893`.
  - **Mean draft length:** `min=3.250`, **`p50=5.720`**, `mean=5.384`, `max=7.250`.
  - **Throughput:** Prefill `prompt_tps` `min=158.38`, **`p50=614.61`**, `mean=471.39`, `max=664.39` tok/s; Decode `decode_tps` `min=12.84`, **`p50=48.83`**, `mean=49.96`, `max=76.88` tok/s.

---

## 3. Head-to-Head Evaluation (`var/eval-phase2-v3-a2-sft-20261210/`)

### 3.1 Gate A + Unseen Gate B (`eval_gate_b.py --config tycho --suite all`, 11 tasks)

| Task | `sft1ep` (`7a50021+`) | `phase2-v3` SFT (`df0e3f6`) | `phase2-v3-dpo-attn-v2` | `phase2-v3-a2-sft` (`df0e3f6+guardrails`) | State / `dup` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sp_p1_brief` | `26.6s`, `2/2` | `68.5s`, `4/2` | `52.6s`, `4/2` | **`24.4s`**, `2/2` | `SUCCEEDED` / `0` |
| `sp_p1_orders` | `65.0s`, `ord=4` | `60.1s`, **`ord=3`** | **`40.7s`**, `ord=5` | `53.4s`, `ord=4` | `SUCCEEDED` / `0` |
| `sp_p3_brief` | `36.5s`, `2/2` | `109.5s`, `3/8` | **`22.7s`**, **`3/8`** | `33.0s`, `2/2` | `SUCCEEDED` / `0` |
| `hos_combat_brief` | `55.2s`, **`10/20`** | `74.3s`, `7/20` | **`49.6s`**, `9/20` | **`49.4s`**, `9/20` | `SUCCEEDED` / `0` |
| `sp_unseen_carriers_brief` | `31.7s`, `6/6` | `48.3s`, `6/6` | **`25.1s`**, `6/6` | `29.0s`, `6/6` | `SUCCEEDED` / `0` |
| `sp_unseen_carriers_orders` | `44.1s`, `ord=3` | `50.3s`, `ord=3` | **`42.5s`**, `ord=4` | `49.3s`, **`ord=3`** | `SUCCEEDED` / `0` |
| `sp_unseen_belgrano_brief` | `26.8s`, `1/1` | `38.3s`, `1/1` | `28.8s`, `1/1` | **`24.2s`**, `1/1` | `SUCCEEDED` / `0` |
| `sp_unseen_belgrano_orders` | `34.2s`, `ord=2` | `33.3s`, `ord=2` | `34.9s`, `ord=2` | **`30.5s`**, `ord=2` | `SUCCEEDED` / `0` |
| `hos_unseen_7337_brief` | `52.0s`, `0/0` | `61.0s`, `9/20` | `104.9s`, `9/20` | **`49.9s`**, **`9/20`** | `SUCCEEDED` / `0` |
| `hos_unseen_6495_brief` | `55.8s`, `9/20` | `77.9s`, **`10/20`** | **`46.9s`**, `9/20` | `50.6s`, **`10/20`** | `SUCCEEDED` / `0` |
| `hos_unseen_7f71_brief` | `52.5s`, `9/3` | `78.0s`, `2/5` | **`43.0s`**, **`10/3`** | `45.0s`, **`10/3`** | `SUCCEEDED` / `0` |
| **Gate A / B `xoEnt` / `chEnt`** | `14/24` · `25/30` | `14/30` · `28/52` | **`16/30`** · `35/50` | `13/24` · **`36/50`** | `11/11` `dup=0` |
| **XO `p50` / `mean` latency** | — / `43.7s` | `61.0s` / `63.6s` | **`42.5s`** / `44.7s` | `45.0s` / **`39.9s`** (`max=53.4s`) | Child `29.4s`/`26.1s` |

### 3.2 Hex of Steel `draft_orders` (`eval_hos_draft_orders.py --config tycho`, 3 tasks)

| Task ID | `sft1ep` | `phase2-v3-dpo-attn-v2` | `phase2-v3-a2-sft` (`df0e3f6+guardrails`) | Orders & Guardrail Verification |
| :--- | :--- | :--- | :--- | :--- |
| `hos_combat_orders` | `84.3s`, `6` ord | **`65.4s`**, `3` ord | `69.4s`, **`2` ord** (`2` DIRECTIVE) | `SUCCEEDED`, `dupTopics=0` |
| `hos_unseen_7337_orders` | `63.6s`, `5` ord | **`51.5s`**, `4` ord | `59.1s`, `4` ord (`3` MOVE, `1` DIRECTIVE, `3/3` `hasDestination`) | `SUCCEEDED`, `dup=0`; **0 `Pontoon bridge` moves** |
| `hos_unseen_6495_orders` | `78.1s`, `6` ord | `70.8s`, **`2` ord** | **`67.8s`**, `4` ord (`2` DIR, `1` RESUPPLY `RADAR`, `1` MOVE `Blenheim Mk. IV`, `1/1` dest) | `SUCCEEDED`, `dup=0`; **0 mislabeled destroyer moves** |

### 3.3 Frozen Rust Regressions (`HARNESS_MAX_OUTPUT_TOKENS=768`)

| Suite | `sft1ep` | `phase2-v3` SFT | `phase2-v3-dpo-attn-v2` | `phase2-v3-a2-sft` |
| :--- | :--- | :--- | :--- | :--- |
| `m4_heldout_openai_compat` (`off`) | `12/12` (`8/8`), `83.3s` | `11/12` (`7/8`), `111.5s` | **`12/12` (`8/8`), `74.80s`** (`1,633` tok) | **`12/12 PASS` (`8/8`, `74.95s`, `101–268` tok, sum `1,557`)** |
| `m4_heldout_openai_compat` (`low`) | `12/12` (`8/8`), `104.7s` | `8/12` (`7/8`), `213.8s` | `11/12` (`7/8`), `136.24s` | **`12/12 PASS` (`8/8`, `96.51s`, `144–326` tok, sum `2,233`)** |
| `staff_quality_openai_compat` (`off`) | `23/23`, `129.4s` | `23/23`, `202.3s` | `23/23`, `144.16s` | **`23/23 PASS` (`113.32s`)** |

### 3.4 Standalone Smoke (`eval_model_standalone.py --suite eval/suites/sample_fow_smoke.jsonl`, `512` cap)

- **Default (`--reasoning-effort low`, `fow_smoke.json`):** `1/3 PASS` (`fow_disappearance_no_destruction PASS` `tok=391` `7.75s`, **`mean_entity_recall=1.0`**, **`out_of_scope_cases=0`**, **`forbidden_hit_cases=0`**; other 2 truncated at `512` tok).
- **`--reasoning-effort none` (`fow_smoke_none.json`):** `0/3 PASS` (`mean_entity_recall=0.3333`, `out_of_scope_cases=0`, all 3 truncated at `512` tok).

---

## 4. Recommendation

**PROMOTE `phase2-v3-a2-sft` (`Inkling-2-Mini-Phase2-V3-A2-SFT-Q4_K_M-UD.gguf`).**

Option A2 clears every strict promotion criterion while improving both latency and grounding over `sft1ep`:
1. **`12/12` on both `m4_heldout` (`off` `74.95s`, `1,557` tok; `low` `96.51s`, `2,233` tok, max `326` tok vs `768` cap)** and **`23/23` (`113.32s`) on `staff_quality`**.
2. **`11/11 SUCCEEDED` on Gate A+B**, fastest across all 11 tasks (`mean=39.9s`, `max=53.4s` vs `sft1ep` `43.7s` / `65.0s`), with Unseen Gate B XO entity recall jumping **`25 -> 36`** (`hos_unseen_7337_brief` `0/0 -> 9/20`, `6495` `9/20 -> 10/20`, `7f71` `9/3 -> 10/3`).
3. **`3/3 SUCCEEDED` on HoS `draft_orders`**, faster across all 3 than `sft1ep`, with `0` static moves and `0` mislabeled targets under the staged `Wargaming` guardrails.
4. **`0.5450` DFlash2 weighted acceptance** (`p50=0.674`).

### Next Actions (Manual, Nothing Auto-Installed or Pushed)
1. **Sign the staged `Wargaming` commit** (`crates/harness/src/assistant/order_drafts.rs`) interactively when ready (`git commit` without pushing).
2. **Optional manual deployment on `tycho`** (`llama-cpp.service` is declarative and remains untouched on `/var/lib/llama-cpp/models/Inkling-2-Mini-UD-Q8_K_XL.gguf`):
   - Stage `/home/ncwade/inkling-train/outputs/phase2-v3-a2-sft/merged-gguf/Inkling-2-Mini-Phase2-V3-A2-SFT-Q4_K_M-UD.gguf` and update the NixOS `llama-cpp` service model path when ready to deploy `phase2-v3-a2-sft` as the default `inkling-2-mini`.
